use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Official Apple CDN URL for iPhone 8 (iPhone10,1 / iPhone10,4) iOS 11.4.1 (15G77) — unencrypted APFS RootFS.
pub const IPHONE8_IOS11_URL: &str =
    "https://updates.cdn-apple.com/2018/ios/091-74947-20180709-8142FEBA-7C1C-11E8-B207-AC5B544C24EB/iPhone_4.7_P3_11.0_11.4.1_15G77_Restore.ipsw";
pub const IPHONE8_IOS11_SIZE: u64 = 2_921_000_000;
pub const IPHONE8_IOS11_BUILD: &str = "15G77";

#[derive(Debug, Clone)]
pub struct FirmwareInfo {
    pub root: PathBuf,
    pub product_name: String,
    pub product_version: String,
    pub product_build: String,
    pub has_dyld: bool,
    pub has_shared_cache: bool,
    pub shared_cache_bytes: u64,
}

impl FirmwareInfo {
    pub fn inspect(root: &Path) -> io::Result<Self> {
        let plist_path = root.join("System/Library/CoreServices/SystemVersion.plist");
        let value = plist::Value::from_file(&plist_path)
            .map_err(|e| io::Error::other(format!("read {}: {e}", plist_path.display())))?;
        let dict = value
            .as_dictionary()
            .ok_or_else(|| io::Error::other("SystemVersion.plist is not a dictionary"))?;
        let get_str = |k: &str| {
            dict.get(k)
                .and_then(|v| v.as_string())
                .unwrap_or("unknown")
                .to_string()
        };
        let dyld_path = root.join("usr/lib/dyld");
        let cache_path = root.join("System/Library/Caches/com.apple.dyld/dyld_shared_cache_arm64");
        let cache_bytes = fs::metadata(&cache_path).map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            root: root.to_path_buf(),
            product_name: get_str("ProductName"),
            product_version: get_str("ProductVersion"),
            product_build: get_str("ProductBuildVersion"),
            has_dyld: dyld_path.is_file(),
            has_shared_cache: cache_bytes > 0,
            shared_cache_bytes: cache_bytes,
        })
    }
}

/// Inspects an IPSW archive and returns the OS RootFS DMG filename from BuildManifest.plist.
pub fn find_rootfs_dmg_in_ipsw(ipsw: &Path) -> io::Result<String> {
    let file = File::open(ipsw)?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| io::Error::other(format!("open ipsw zip: {e}")))?;
    let mut manifest_bytes = Vec::new();
    {
        let mut manifest = archive
            .by_name("BuildManifest.plist")
            .map_err(|e| io::Error::other(format!("missing BuildManifest.plist: {e}")))?;
        manifest.read_to_end(&mut manifest_bytes)?;
    }
    let value = plist::Value::from_reader(io::Cursor::new(&manifest_bytes))
        .map_err(|e| io::Error::other(format!("parse BuildManifest.plist: {e}")))?;
    if let Some(identities) = value
        .as_dictionary()
        .and_then(|d| d.get("BuildIdentities"))
        .and_then(|v| v.as_array())
    {
        for id in identities {
            if let Some(path) = id
                .as_dictionary()
                .and_then(|d| d.get("Manifest"))
                .and_then(|v| v.as_dictionary())
                .and_then(|d| d.get("OS"))
                .and_then(|v| v.as_dictionary())
                .and_then(|d| d.get("Info"))
                .and_then(|v| v.as_dictionary())
                .and_then(|d| d.get("Path"))
                .and_then(|v| v.as_string())
            {
                return Ok(path.to_string());
            }
        }
    }
    // Fallback: largest .dmg in the IPSW
    let mut largest: Option<(String, u64)> = None;
    for idx in 0..archive.len() {
        if let Ok(entry) = archive.by_index(idx) {
            let name = entry.name().to_string();
            if name.ends_with(".dmg") {
                let size = entry.size();
                if largest.as_ref().is_none_or(|(_, s)| size > *s) {
                    largest = Some((name, size));
                }
            }
        }
    }
    largest
        .map(|(n, _)| n)
        .ok_or_else(|| io::Error::other("no RootFS DMG found in IPSW"))
}

/// Extracts an unencrypted iOS 11-15 iPhone 8 IPSW into `destination` using macOS `hdiutil` + `rsync`.
pub fn extract_ipsw_macos(ipsw: &Path, destination: &Path) -> io::Result<FirmwareInfo> {
    let dmg_name = find_rootfs_dmg_in_ipsw(ipsw)?;
    let temp = std::env::temp_dir().join(format!("iphone8-ipsw-{}", std::process::id()));
    let mount = temp.join("mnt");
    let _ = fs::remove_dir_all(&temp);
    fs::create_dir_all(&mount)?;

    let dmg_path = temp.join(&dmg_name);
    {
        let file = File::open(ipsw)?;
        let mut archive = zip::ZipArchive::new(file)
            .map_err(|e| io::Error::other(format!("open ipsw zip: {e}")))?;
        let mut entry = archive
            .by_name(&dmg_name)
            .map_err(|e| io::Error::other(format!("extract {dmg_name}: {e}")))?;
        if let Some(parent) = dmg_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out = File::create(&dmg_path)?;
        io::copy(&mut entry, &mut out)?;
    }

    let attach = Command::new("/usr/bin/hdiutil")
        .args([
            "attach",
            "-readonly",
            "-nobrowse",
            "-noverify",
            "-mountpoint",
        ])
        .arg(&mount)
        .arg(&dmg_path)
        .output()?;
    if !attach.status.success() {
        let _ = fs::remove_dir_all(&temp);
        return Err(io::Error::other(format!(
            "hdiutil attach failed: {}",
            String::from_utf8_lossy(&attach.stderr)
        )));
    }

    let staging = destination.with_extension("staging");
    let _ = fs::remove_dir_all(&staging);
    fs::create_dir_all(&staging)?;

    let rsync = Command::new("/usr/bin/rsync")
        .args([
            "-a",
            "--no-devices",
            "--no-specials",
            "--exclude=/.file",
            "--exclude=/.ba",
            "--ignore-errors",
        ])
        .arg(format!("{}/", mount.display()))
        .arg(format!("{}/", staging.display()))
        .output()?;

    let _ = Command::new("/usr/bin/hdiutil")
        .args(["detach", "-force"])
        .arg(&mount)
        .output();
    let _ = fs::remove_dir_all(&temp);

    let rsync_ok = rsync.status.success() || rsync.status.code() == Some(23);
    if !rsync_ok || !staging.join("System/Library/CoreServices/SystemVersion.plist").is_file() {
        let _ = fs::remove_dir_all(&staging);
        return Err(io::Error::other(format!(
            "rsync RootFS failed: {}",
            String::from_utf8_lossy(&rsync.stderr)
        )));
    }

    let _ = fs::remove_dir_all(destination);
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::rename(&staging, destination)?;
    FirmwareInfo::inspect(destination)
}
