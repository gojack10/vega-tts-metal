//! Stage A integration tests: shell out to the release binary, parse stdout,
//! assert against checked-in snapshot files.
//!
//! Run with: cargo test --release -- --test-threads=1
//! Update snapshots: UPDATE_SNAPSHOTS=1 cargo test --release

use std::path::{Path, PathBuf};
use std::process::Command;

/// Locate the release binary. Panic if it hasn't been built.
fn binary_path() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("release")
        .join("engine");
    assert!(p.exists(), "Release binary not found at {:?}. Run `cargo build --release` first.", p);
    p
}

/// Locate the checkpoint directory.
fn checkpoint_dir() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("checkpoints")
        .join("openaudio-s1-mini");
    assert!(p.exists(), "Checkpoint dir not found at {:?}", p);
    p
}

fn snapshots_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("snapshots")
}

// =========================================================================
// Test 1: DAC correctness (--mode t6)
// =========================================================================

#[test]
fn t6_dac_correctness() {
    let output = Command::new(binary_path())
        .arg("--checkpoint-dir")
        .arg(checkpoint_dir())
        .arg("--mode")
        .arg("t6")
        .output()
        .expect("failed to execute binary");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    // Must exit 0
    assert!(
        output.status.success(),
        "t6 exited with non-zero status.\nstdout:\n{}\nstderr:\n{}",
        stdout, stderr
    );

    // Must contain "T6 RESULT: PASS"
    assert!(
        stdout.contains("T6 RESULT: PASS"),
        "t6 did not report PASS.\nstdout:\n{}",
        stdout
    );

    // Parse each step's max_diff and verify it matches within tolerance
    let snapshot_path = snapshots_dir().join("t6_baseline.json");
    let snapshot: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&snapshot_path).unwrap()).unwrap();

    let steps = snapshot["steps"].as_object().unwrap();
    for (name, info) in steps {
        let tol = info["tol"].as_f64().unwrap();
        // Find the line for this step
        let pattern = format!("{}: max_diff=", name);
        let line = stdout
            .lines()
            .find(|l| l.contains(&pattern))
            .unwrap_or_else(|| panic!("Could not find step '{}' in t6 output", name));

        // Extract max_diff value
        let max_diff_str = line
            .split("max_diff=")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap();
        let max_diff: f64 = max_diff_str.parse().unwrap_or_else(|_| {
            panic!("Could not parse max_diff from '{}' in line: {}", max_diff_str, line)
        });

        assert!(
            max_diff < tol,
            "Step '{}' max_diff={} exceeds tolerance={}",
            name, max_diff, tol
        );

        // Verify it still says PASS
        assert!(
            line.contains("PASS"),
            "Step '{}' did not PASS: {}",
            name, line
        );
    }

    // Optionally update snapshots
    if std::env::var("UPDATE_SNAPSHOTS").is_ok() {
        update_t6_snapshot(&stdout, &snapshot_path);
    }
}

fn update_t6_snapshot(stdout: &str, path: &Path) {
    let mut steps = serde_json::Map::new();
    let step_names = [
        "pre_post_module", "post_post_module", "post_quantizer_decode",
        "post_initial_conv", "post_block_0", "post_block_1",
        "post_block_2", "post_block_3", "final_audio",
    ];

    for name in &step_names {
        let pattern = format!("{}: max_diff=", name);
        if let Some(line) = stdout.lines().find(|l| l.contains(&pattern)) {
            let max_diff_str = line.split("max_diff=").nth(1).unwrap()
                .split_whitespace().next().unwrap();
            let tol_str = line.split("tol=").nth(1).unwrap()
                .split_whitespace().next().unwrap();
            let max_diff: f64 = max_diff_str.parse().unwrap();
            let tol: f64 = tol_str.parse().unwrap();

            let mut entry = serde_json::Map::new();
            entry.insert("max_diff".into(), serde_json::json!(max_diff));
            entry.insert("tol".into(), serde_json::json!(tol));
            steps.insert(name.to_string(), serde_json::Value::Object(entry));
        }
    }

    let result = if stdout.contains("T6 RESULT: PASS") { "PASS" } else { "FAIL" };
    let snapshot = serde_json::json!({
        "description": "T6 DAC correctness baseline (auto-updated)",
        "steps": steps,
        "result": result,
    });
    std::fs::write(path, serde_json::to_string_pretty(&snapshot).unwrap()).unwrap();
    eprintln!("Updated t6 snapshot at {:?}", path);
}

// =========================================================================
// Test 2: Token determinism (--mode generate)
// =========================================================================

#[test]
fn generate_token_determinism() {
    let output = Command::new(binary_path())
        .arg("--checkpoint-dir")
        .arg(checkpoint_dir())
        .arg("--mode")
        .arg("generate")
        .output()
        .expect("failed to execute binary");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success(),
        "generate exited with non-zero status.\nstdout:\n{}\nstderr:\n{}",
        stdout, stderr
    );

    // Parse token sequence from "[B0] chunk=N step=N: tok=XXXXX" lines
    let mut tokens: Vec<u64> = Vec::new();
    for line in stdout.lines() {
        if line.contains("step=") && line.contains("tok=") && line.contains("[B0]") {
            if let Some(tok_part) = line.split("tok=").nth(1) {
                if let Some(tok_str) = tok_part.split_whitespace().next() {
                    if let Ok(tok) = tok_str.parse::<u64>() {
                        tokens.push(tok);
                    }
                }
            }
        }
    }

    assert!(!tokens.is_empty(), "No tokens parsed from generate output");

    // Load snapshot
    let snapshot_path = snapshots_dir().join("generate_baseline.json");
    let snapshot: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&snapshot_path).unwrap()).unwrap();

    let expected_tokens: Vec<u64> = snapshot["token_sequence"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();

    // Token count must match
    assert_eq!(
        tokens.len(),
        expected_tokens.len(),
        "Token count mismatch: got {} expected {}.\nGot: {:?}\nExpected: {:?}",
        tokens.len(),
        expected_tokens.len(),
        tokens,
        expected_tokens
    );

    // Exact token match
    for (i, (got, exp)) in tokens.iter().zip(expected_tokens.iter()).enumerate() {
        assert_eq!(
            got, exp,
            "Token mismatch at step {}: got {} expected {}",
            i, got, exp
        );
    }

    // Optionally update
    if std::env::var("UPDATE_SNAPSHOTS").is_ok() {
        update_generate_snapshot(&stdout, &snapshot_path);
    }
}

// =========================================================================
// Test 3: Audio output validity
// =========================================================================

#[test]
fn generate_audio_output() {
    // This test runs after generate_token_determinism produces output.wav
    let wav_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("output.wav");

    // If output.wav doesn't exist yet, run generate
    if !wav_path.exists() {
        let output = Command::new(binary_path())
            .arg("--checkpoint-dir")
            .arg(checkpoint_dir())
            .arg("--mode")
            .arg("generate")
            .output()
            .expect("failed to execute binary");
        assert!(output.status.success(), "generate failed");
    }

    assert!(wav_path.exists(), "output.wav was not produced");

    let wav_bytes = std::fs::read(&wav_path).unwrap();
    assert!(wav_bytes.len() > 44, "output.wav is too small (only header?)");

    // Verify WAV header magic
    assert_eq!(&wav_bytes[0..4], b"RIFF", "Not a valid WAV file");
    assert_eq!(&wav_bytes[8..12], b"WAVE", "Not a valid WAV file");

    // Check audio hash against snapshot
    let snapshot_path = snapshots_dir().join("generate_baseline.json");
    let snapshot: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&snapshot_path).unwrap()).unwrap();

    let expected_hash = snapshot["audio_sha256"].as_str().unwrap();
    let actual_hash = sha256_hex(&wav_bytes);

    assert_eq!(
        actual_hash, expected_hash,
        "Audio hash mismatch!\n  got:      {}\n  expected: {}\nThis means the generated audio has changed.",
        actual_hash, expected_hash
    );
}

/// Minimal SHA-256 using Command (avoids adding a dep).
fn sha256_hex(data: &[u8]) -> String {
    use std::io::Write;
    let mut child = Command::new("shasum")
        .arg("-a")
        .arg("256")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("shasum not found");
    child.stdin.as_mut().unwrap().write_all(data).unwrap();
    let out = child.wait_with_output().unwrap();
    let s = String::from_utf8_lossy(&out.stdout);
    s.split_whitespace().next().unwrap_or("").to_string()
}

// =========================================================================
// Test 4: Speed bounds
// =========================================================================

#[test]
fn generate_speed_bounds() {
    let output = Command::new(binary_path())
        .arg("--checkpoint-dir")
        .arg(checkpoint_dir())
        .arg("--mode")
        .arg("generate")
        .output()
        .expect("failed to execute binary");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "generate failed");

    // Parse "=== Generation complete in X.Xs ==="
    let time_s = stdout
        .lines()
        .find(|l| l.contains("Generation complete in"))
        .and_then(|l| {
            l.split("in ").nth(1)
                .and_then(|s| s.trim_end_matches("s ===").trim().parse::<f64>().ok())
        })
        .expect("Could not parse generation time from output");

    let snapshot_path = snapshots_dir().join("generate_baseline.json");
    let snapshot: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&snapshot_path).unwrap()).unwrap();

    let baseline = snapshot["baseline_time_s"].as_f64().unwrap();
    let tolerance_pct = snapshot["speed_tolerance_pct"].as_f64().unwrap();
    let max_allowed = baseline * (1.0 + tolerance_pct / 100.0);

    assert!(
        time_s <= max_allowed,
        "Generation too slow: {:.1}s > {:.1}s (baseline {:.1}s + {}% tolerance)",
        time_s, max_allowed, baseline, tolerance_pct
    );

    eprintln!(
        "Speed check: {:.1}s (baseline {:.1}s, max {:.1}s) OK",
        time_s, baseline, max_allowed
    );
}

// =========================================================================
// Test 5: Compile cleanliness (zero errors)
// =========================================================================

#[test]
fn compile_no_errors() {
    let output = Command::new("cargo")
        .arg("build")
        .arg("--release")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("failed to run cargo build");

    assert!(
        output.status.success(),
        "cargo build --release failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

// =========================================================================
// Snapshot updater for generate
// =========================================================================

fn update_generate_snapshot(stdout: &str, path: &Path) {
    let mut tokens: Vec<u64> = Vec::new();
    for line in stdout.lines() {
        if line.contains("step=") && line.contains("tok=") && line.contains("[B0]") {
            if let Some(tok_part) = line.split("tok=").nth(1) {
                if let Some(tok_str) = tok_part.split_whitespace().next() {
                    if let Ok(tok) = tok_str.parse::<u64>() {
                        tokens.push(tok);
                    }
                }
            }
        }
    }

    // Parse total tokens from "N chunks, M total tokens"
    let total_tokens = stdout.lines()
        .find(|l| l.contains("total tokens"))
        .and_then(|l| l.split(',').nth(1))
        .and_then(|s| s.trim().split_whitespace().next())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(tokens.len() as u64 - 1); // -1 for im_end

    // Parse num chunks
    let num_chunks = stdout.lines()
        .find(|l| l.contains("total tokens"))
        .and_then(|l| l.trim().split_whitespace().next())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(1);

    // Parse audio samples
    let audio_samples = stdout.lines()
        .find(|l| l.contains("audio samples"))
        .and_then(|l| l.trim().split_whitespace().next())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);

    // Parse generation time
    let time_s = stdout.lines()
        .find(|l| l.contains("Generation complete in"))
        .and_then(|l| l.split("in ").nth(1))
        .and_then(|s| s.trim_end_matches("s ===").trim().parse::<f64>().ok())
        .unwrap_or(0.0);

    // Get audio hash
    let wav_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("output.wav");
    let audio_hash = if wav_path.exists() {
        let wav_bytes = std::fs::read(&wav_path).unwrap();
        sha256_hex(&wav_bytes)
    } else {
        "unknown".to_string()
    };

    let audio_duration = audio_samples as f64 / 44100.0;

    let snapshot = serde_json::json!({
        "description": "Generate mode baseline (auto-updated)",
        "token_sequence": tokens,
        "total_tokens": total_tokens,
        "num_chunks": num_chunks,
        "audio_samples": audio_samples,
        "audio_duration_s": (audio_duration * 10.0).round() / 10.0,
        "audio_sha256": audio_hash,
        "baseline_time_s": (time_s * 10.0).round() / 10.0,
        "speed_tolerance_pct": 30,
    });

    std::fs::write(path, serde_json::to_string_pretty(&snapshot).unwrap()).unwrap();
    eprintln!("Updated generate snapshot at {:?}", path);
}
