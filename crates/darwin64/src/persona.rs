use std::path::Path;

/// Authentic iPhone 8 (Global, iPhone10,1 / D20AP / Apple A11 Bionic t8015) hardware & OS identity.
#[derive(Debug, Clone)]
pub struct Iphone8Persona {
    pub product_name: String,
    pub product_version: String,
    pub product_build: String,
    pub kernel_release: String,
    pub machine: String,
    pub model: String,
    pub target_type: String,
    pub hostname: String,
    pub ncpu: u32,
    pub memsize: u64,
    pub pagesize: u32,
    pub cachelinesize: u32,
    pub cputype: u32,
    pub cpusubtype: u32,
    pub cpufamily: u32,
    pub tbfrequency: u64,
}

impl Default for Iphone8Persona {
    fn default() -> Self {
        Self {
            product_name: "iPhone OS".to_string(),
            product_version: "11.4.1".to_string(),
            product_build: "15G77".to_string(),
            kernel_release: "17.7.0".to_string(),
            machine: "iPhone10,1".to_string(),
            model: "D20AP".to_string(),
            target_type: "D20".to_string(),
            hostname: "iPhone-8".to_string(),
            ncpu: 6,                        // Apple A11 Bionic: 2 Monsoon + 4 Mistral
            memsize: 2 * 1024 * 1024 * 1024, // 2 GiB LPDDR4X
            pagesize: 16384,                // 16 KiB arm64 iOS pages
            cachelinesize: 64,
            cputype: 0x0100_000c,           // CPU_TYPE_ARM64
            cpusubtype: 0x0000_0002,        // CPU_SUBTYPE_ARM64_V8
            cpufamily: 0xe0da_d41c,         // CPUFAMILY_ARM_MONSOON_MISTRAL (Apple A11)
            tbfrequency: 24_000_000,        // 24 MHz Apple SoC timebase
        }
    }
}

impl Iphone8Persona {
    /// Enriches the persona from a real unpacked iPhone 8 RootFS `SystemVersion.plist` if present.
    pub fn from_firmware_root(root: Option<&Path>) -> Self {
        let mut p = Self::default();
        if let Some(root) = root {
            let plist_path = root.join("System/Library/CoreServices/SystemVersion.plist");
            if let Ok(val) = plist::Value::from_file(&plist_path) {
                if let Some(dict) = val.as_dictionary() {
                    if let Some(s) = dict.get("ProductName").and_then(|v| v.as_string()) {
                        p.product_name = s.to_string();
                    }
                    if let Some(s) = dict.get("ProductVersion").and_then(|v| v.as_string()) {
                        p.product_version = s.to_string();
                    }
                    if let Some(s) = dict.get("ProductBuildVersion").and_then(|v| v.as_string()) {
                        p.product_build = s.to_string();
                    }
                }
            }
        }
        p
    }

    pub fn sysctl_by_name(&self, name: &str) -> Option<SysctlValue> {
        match name {
            "hw.machine" => Some(SysctlValue::String(self.machine.clone())),
            "hw.model" => Some(SysctlValue::String(self.model.clone())),
            "hw.targettype" => Some(SysctlValue::String(self.target_type.clone())),
            "kern.ostype" => Some(SysctlValue::String("Darwin".to_string())),
            "kern.osrelease" => Some(SysctlValue::String(self.kernel_release.clone())),
            "kern.osversion" => Some(SysctlValue::String(self.product_build.clone())),
            "kern.osproductversion" => Some(SysctlValue::String(self.product_version.clone())),
            "kern.hostname" => Some(SysctlValue::String(self.hostname.clone())),
            "kern.version" => Some(SysctlValue::String(format!(
                "Darwin Kernel Version {}: iPhone8-A11-Userland/RELEASE_ARM64_T8015",
                self.kernel_release
            ))),
            "hw.ncpu" | "hw.activecpu" | "hw.physicalcpu" | "hw.physicalcpu_max"
            | "hw.logicalcpu" | "hw.logicalcpu_max" | "hw.packages" => {
                Some(SysctlValue::U32(if name == "hw.packages" { 1 } else { self.ncpu }))
            }
            "hw.pagesize" | "vm.pagesize" => Some(SysctlValue::U32(self.pagesize)),
            "hw.cachelinesize" => Some(SysctlValue::U32(self.cachelinesize)),
            "hw.cputype" => Some(SysctlValue::U32(self.cputype)),
            "hw.cpusubtype" => Some(SysctlValue::U32(self.cpusubtype)),
            "hw.cpufamily" => Some(SysctlValue::U32(self.cpufamily)),
            "hw.memsize" => Some(SysctlValue::U64(self.memsize)),
            "hw.tbfrequency" => Some(SysctlValue::U64(self.tbfrequency)),
            "hw.cpu64bit_capable" | "hw.optional.arm64" | "hw.optional.neon"
            | "hw.optional.neon_fp16" | "hw.optional.armv8_1_atomics"
            | "hw.optional.armv8_crc32" => Some(SysctlValue::U32(1)),
            "hw.optional.arm.FEAT_PAuth" => Some(SysctlValue::U32(0)), // A11 has no PAC
            "kern.secure_kernel" | "kern.bootargs" => Some(SysctlValue::String(String::new())),
            "kern.osvariant_status" => Some(SysctlValue::U64(0)),
            "kern.usrstack64" => Some(SysctlValue::U64(0x0000_0001_6fe0_0000)),
            "kern.maxvnodes" => Some(SysctlValue::U32(20480)),
            "kern.maxproc" => Some(SysctlValue::U32(1000)),
            "kern.maxfiles" | "kern.maxfilesperproc" => Some(SysctlValue::U32(12288)),
            "kern.argmax" => Some(SysctlValue::U32(262144)),
            "kern.ngroups" => Some(SysctlValue::U32(16)),
            "kern.safeboot" | "kern.singleuser" | "kern.development" => Some(SysctlValue::U32(0)),
            "vm.page_free_count" => Some(SysctlValue::U32(65536)),
            "hw.busfrequency" => Some(SysctlValue::U32(100_000_000)),
            "hw.cpufrequency" => Some(SysctlValue::U32(2_390_000_000)),
            _ => None,
        }
    }

    pub fn sysctl_by_mib(&self, mib: &[u32]) -> Option<SysctlValue> {
        // CTL_KERN = 1, CTL_VM = 2, CTL_HW = 6
        match mib {
            [1, 1] => self.sysctl_by_name("kern.ostype"),
            [1, 2] => self.sysctl_by_name("kern.osrelease"),
            [1, 4] => self.sysctl_by_name("kern.version"),
            [1, 8] => self.sysctl_by_name("kern.argmax"),
            [1, 10] => self.sysctl_by_name("kern.hostname"),
            [1, 21] => {
                // kern.boottime (struct timeval: i64 tv_sec, i64 tv_usec)
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs()
                    .saturating_sub(3600);
                let mut b = [0u8; 16];
                b[0..8].copy_from_slice(&now.to_le_bytes());
                Some(SysctlValue::Bytes(b.to_vec()))
            }
            [1, 65] => self.sysctl_by_name("kern.osversion"),
            [1, 14, 1, _pid] => {
                // CTL_KERN, KERN_PROC, KERN_PROC_PID -> 648-byte 64-bit kinfo_proc
                let mut kp = vec![0u8; 648];
                kp[40..44].copy_from_slice(&100i32.to_le_bytes()); // p_pid
                kp[243..249].copy_from_slice(b"guest\0"); // p_comm
                Some(SysctlValue::Bytes(kp))
            }
            [2, 5] => {
                // CTL_VM, VM_SWAPUSAGE (struct xsw_usage = 32 bytes)
                Some(SysctlValue::Bytes(vec![0u8; 32]))
            }
            [6, 1] => self.sysctl_by_name("hw.machine"),
            [6, 2] => self.sysctl_by_name("hw.model"),
            [6, 3] => self.sysctl_by_name("hw.ncpu"),
            [6, 4] => Some(SysctlValue::U32(1234)), // hw.byteorder little-endian
            [6, 5] => Some(SysctlValue::U32(self.memsize.min(u32::MAX as u64) as u32)),
            [6, 7] => self.sysctl_by_name("hw.pagesize"),
            [6, 16] => self.sysctl_by_name("hw.cachelinesize"),
            [6, 24] => self.sysctl_by_name("hw.memsize"),
            [6, 25] => self.sysctl_by_name("hw.activecpu"),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum SysctlValue {
    String(String),
    U32(u32),
    U64(u64),
    Bytes(Vec<u8>),
}

impl SysctlValue {
    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            SysctlValue::String(s) => {
                let mut v = s.as_bytes().to_vec();
                v.push(0);
                v
            }
            SysctlValue::U32(n) => n.to_le_bytes().to_vec(),
            SysctlValue::U64(n) => n.to_le_bytes().to_vec(),
            SysctlValue::Bytes(b) => b.clone(),
        }
    }
}

/// XNU 64-bit arm64 CommPage base address (`_COMM_PAGE64_BASE_ADDRESS`).
pub const COMM_PAGE64_BASE: u64 = 0x0000_000f_ffff_c000;

/// Builds a 16 KiB Darwin arm64 CommPage reflecting the iPhone 8 (A11 Bionic) hardware persona.
pub fn build_commpage(persona: &Iphone8Persona) -> Vec<u8> {
    let mut page = vec![0u8; 16384];
    // Signature at +0x00 ("commpage 64-bit\0")
    let sig = b"commpage 64-bit\0";
    page[0..sig.len()].copy_from_slice(sig);
    // +0x1E: commpage version (u16) = 13 (iOS 11 / Darwin 17)
    page[0x1e..0x20].copy_from_slice(&13u16.to_le_bytes());
    // +0x20: cpu_capabilities (u32) — note: on XNU arm64, 0x22 is ncpus, 0x24/0x25 are page shifts
    page[0x20..0x22].copy_from_slice(&0x003fu16.to_le_bytes());
    // +0x22: ncpus (u8)
    page[0x22] = persona.ncpu as u8;
    // +0x24: _COMM_PAGE_USER_PAGE_SHIFT_32 (u8) = 14 (16 KiB)
    page[0x24] = 14;
    // +0x25: _COMM_PAGE_USER_PAGE_SHIFT_64 (u8) = 14 (16 KiB)
    page[0x25] = 14;
    // +0x26: cacheline size (u16) = 64
    page[0x26..0x28].copy_from_slice(&(persona.cachelinesize as u16).to_le_bytes());
    // +0x34: active_cpus (u8), +0x35: physical_cpus (u8), +0x36: logical_cpus (u8)
    page[0x34] = persona.ncpu as u8;
    page[0x35] = persona.ncpu as u8;
    page[0x36] = persona.ncpu as u8;
    // +0x37: _COMM_PAGE_KERNEL_PAGE_SHIFT (u8) = 14 (16 KiB)
    page[0x37] = 14;
    // +0x38: memory_size (u64)
    page[0x38..0x40].copy_from_slice(&persona.memsize.to_le_bytes());
    // +0x40: cpu_family (u32)
    page[0x40..0x44].copy_from_slice(&persona.cpufamily.to_le_bytes());
    // +0x50: timebase_info (numer=1, denom=1)
    page[0x50..0x54].copy_from_slice(&1u32.to_le_bytes());
    page[0x54..0x58].copy_from_slice(&1u32.to_le_bytes());
    // +0x80: user_pageshift backup (u8) = 14 (16 KiB)
    page[0x80] = 14;
    // +0x88: _COMM_PAGE_TIMEBASE_OFFSET (u64) = 0
    // +0x90: _COMM_PAGE_USER_TIMEBASE (u8) = 1 (direct CNTPCT_EL0 fast-path)
    // +0x91: _COMM_PAGE_CONT_HWCLOCK (u8) = 1
    page[0x90] = 1;
    page[0x91] = 1;
    page
}
