//! The `cadmusdump` process: its exit status and messages, which the unit tests in
//! `src/bin/cadmusdump.rs` cannot see.
#![cfg(target_os = "linux")]

use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::process::{Command, Output, Stdio};

fn run(model: &OsStr, stdout: Stdio) -> Output {
    Command::new(env!("CARGO_BIN_EXE_cadmusdump"))
        .arg(model)
        .stdout(stdout)
        .output()
        .expect("cadmusdump starts")
}

#[test]
fn output_that_cannot_be_written_is_an_error() {
    // A container with no component: a dump far smaller than the output buffer.
    let mut model = 24i32.to_le_bytes().to_vec();
    model.extend([0xff; 24 * 8]);
    let path = std::env::temp_dir().join(format!("cadmusdump-full-{}", std::process::id()));
    std::fs::write(&path, model).expect("a temporary file");
    let good = run(path.as_os_str(), Stdio::piped());
    let full = std::fs::File::options()
        .write(true)
        .open("/dev/full")
        .expect("/dev/full");
    let bad = run(path.as_os_str(), full.into());
    let _ = std::fs::remove_file(&path);

    assert_eq!(good.status.code(), Some(0), "{good:?}");
    assert!(!good.stdout.is_empty());
    assert_eq!(bad.status.code(), Some(1), "{bad:?}");
    assert!(bad.stderr.starts_with(b"cadmusdump: "), "{bad:?}");
}

#[test]
fn a_path_that_is_not_utf8_is_not_a_panic() {
    let out = run(OsStr::from_bytes(b"/nonexistent/\xff"), Stdio::piped());
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert!(out.stderr.starts_with(b"cadmusdump: "), "{out:?}");
}
