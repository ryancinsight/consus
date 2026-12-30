#![cfg(all(
    feature = "protected",
    any(target_os = "linux", target_os = "macos", windows)
))]

use consus_io::staged::{Mode, Source, StagedWrite};
use std::io::Write;
use std::time::Instant;

#[test]
#[ignore = "rotating batch comparison for release builds"]
fn compare_visible_replacements() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("record");
    for (bytes, batch) in [(4096, 16), (1024 * 1024, 1)] {
        let payload = vec![42; bytes];
        std::fs::write(&path, &payload)?;
        let mut samples = [const { Vec::new() }; 4];
        for round in 0..44 {
            for offset in 0..4 {
                let i = (round + offset) % 4;
                let start = Instant::now();
                for _ in 0..batch {
                    let guard = (i >= 2).then(|| Source::open(&path)).transpose()?;
                    let mut stage = if i % 2 == 0 {
                        StagedWrite::new(&path, Mode::Replace)?
                    } else {
                        StagedWrite::replace_preserving(&path)?
                    };
                    if let Some(source) = guard {
                        stage = stage.guard(source);
                    }
                    stage.stream().write_all(&payload)?;
                    stage.commit_visible()?;
                }
                let elapsed = start.elapsed().as_nanos() / batch;
                if round >= 4 {
                    samples[i].push(elapsed);
                }
            }
        }
        assert_eq!(std::fs::read(&path)?, payload);
        for (name, mut values) in ["plain", "protected", "guard", "protected_guard"]
            .into_iter()
            .zip(samples)
        {
            values.sort_unstable();
            let median = u128::midpoint(values[19], values[20]);
            eprintln!(
                "bytes={bytes} policy={name} median_ns={median} p10={} p90={} samples={values:?}",
                values[4], values[35]
            );
        }
    }
    Ok(())
}
