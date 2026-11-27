//! Optional host-present timing. Records CPU-side pacing without waiting for
//! GPU completion or logging each frame to stderr.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static CAPTURE: OnceLock<Option<Mutex<Option<Capture>>>> = OnceLock::new();

struct Capture {
    output: BufWriter<File>,
    start: Instant,
    unix_start_ms: u128,
    last_present: Option<Instant>,
    last_drawn: u64,
    sequence: u64,
    last_flush: Instant,
}

impl Capture {
    fn open(path: &std::ffi::OsStr) -> io::Result<Self> {
        let mut output =
            BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
        writeln!(
            output,
            "seq,frame,unix_ms,interval_us,present_us,draws,status,free_ram_mib"
        )?;
        output.flush()?;
        let start = Instant::now();
        let unix_start_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        Ok(Self {
            output,
            start,
            unix_start_ms,
            last_present: None,
            last_drawn: crate::draw::drawn(),
            sequence: 0,
            last_flush: start,
        })
    }

    fn record(&mut self, start: Instant, end: Instant, frame: u64, status: i32) -> io::Result<()> {
        let drawn = crate::draw::drawn();
        let draws = drawn.saturating_sub(self.last_drawn);
        self.last_drawn = drawn;
        let interval = if status == 0 {
            self.last_present
                .replace(end)
                .map_or(0, |previous| (end - previous).as_micros())
        } else {
            // Occluded and failed presents break the timing series.
            self.last_present = None;
            0
        };
        self.sequence += 1;
        let time = self.unix_start_ms + (end - self.start).as_millis();
        let present = (end - start).as_micros();
        write!(
            self.output,
            "{},{frame},{time},{interval},{present},{draws},{status},",
            self.sequence
        )?;
        if interval >= 100_000
            && let Some(free) = crate::residency::free_physical_mib()
        {
            write!(self.output, "{free}")?;
        }
        writeln!(self.output)?;
        if end - self.last_flush >= Duration::from_secs(1) {
            self.output.flush()?;
            self.last_flush = end;
        }
        Ok(())
    }
}

pub(crate) fn begin_present_capture() -> Option<Instant> {
    CAPTURE
        .get_or_init(|| {
            let path = std::env::var_os("VICTORY_PRESENT_TIMES").filter(|path| !path.is_empty())?;
            match Capture::open(&path) {
                Ok(capture) => Some(Mutex::new(Some(capture))),
                Err(error) => {
                    tracing::warn!(?path, %error, "could not open present timing CSV");
                    None
                }
            }
        })
        .as_ref()
        .map(|_| Instant::now())
}

pub(crate) fn end_present_capture(start: Instant, frame: u64, status: i32) {
    let end = Instant::now();
    if let Some(Some(capture)) = CAPTURE.get() {
        let mut capture = capture.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(writer) = capture.as_mut()
            && let Err(error) = writer.record(start, end, frame, status)
        {
            tracing::warn!(%error, "could not write present timing CSV");
            *capture = None;
        }
    }
}

/// Flush the final partial batch before the title's process is terminated.
pub fn finish_capture() {
    if let Some(Some(capture)) = CAPTURE.get() {
        let mut capture = capture.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut writer) = capture.take()
            && let Err(error) = writer.output.flush()
        {
            tracing::warn!(%error, "could not flush present timing CSV");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn present_intervals_break_on_occlusion_and_keep_the_last_batch() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "victory-present-{}-{unique}.csv",
            std::process::id()
        ));
        let mut capture = Capture::open(path.as_os_str()).unwrap();
        let first = capture.start + Duration::from_millis(10);
        for (frame, after, status) in [
            (1, 0, 0),
            (2, 140, 0),
            (3, 160, 1),
            (4, 300, 0),
            (5, 350, 0),
        ] {
            let end = first + Duration::from_millis(after);
            capture
                .record(end - Duration::from_millis(2), end, frame, status)
                .unwrap();
        }
        capture.output.flush().unwrap();
        drop(capture);
        let contents = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let rows: Vec<Vec<&str>> = contents
            .lines()
            .skip(1)
            .map(|line| line.split(',').collect())
            .collect();
        assert!(rows.iter().all(|row| row.len() == 8));
        assert_eq!(
            rows.iter().map(|row| row[3]).collect::<Vec<_>>(),
            ["0", "140000", "0", "0", "50000"]
        );
        assert!(rows.iter().all(|row| row[4] == "2000"));
        assert_eq!(rows[2][6], "1");
    }
}
