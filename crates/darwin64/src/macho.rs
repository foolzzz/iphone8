use a64cpu::mem::{Memory, PAGE_SIZE, PROT_R, PROT_W, PROT_X};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::sync::Arc;

const FAT_MAGIC: u32 = 0xcafe_babe;
const FAT_CIGAM: u32 = 0xbeba_feca;
const MH_MAGIC_64: u32 = 0xfeed_facf;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;

const LC_SEGMENT_64: u32 = 0x19;
const LC_UNIXTHREAD: u32 = 0x05;
const LC_LOAD_DYLINKER: u32 = 0x0e;
const LC_MAIN: u32 = 0x8000_0028;

#[derive(Debug, Clone)]
pub struct Segment64 {
    pub name: String,
    pub vmaddr: u64,
    pub vmsize: u64,
    pub fileoff: u64,
    pub filesize: u64,
    pub initprot: u32,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct MachO64 {
    pub filetype: u32,
    pub segments: Vec<Segment64>,
    pub entry_va: Option<u64>,
    pub entry_offset: Option<u64>,
    pub dylinker: Option<String>,
    pub text_vmaddr: u64,
}

fn read_u32_le(b: &[u8], off: usize) -> io::Result<u32> {
    let slice = b
        .get(off..off + 4)
        .ok_or_else(|| io::Error::other("mach-o truncated u32"))?;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u32_be(b: &[u8], off: usize) -> io::Result<u32> {
    let slice = b
        .get(off..off + 4)
        .ok_or_else(|| io::Error::other("fat mach-o truncated u32"))?;
    Ok(u32::from_be_bytes(slice.try_into().unwrap()))
}

fn read_u64_le(b: &[u8], off: usize) -> io::Result<u64> {
    let slice = b
        .get(off..off + 8)
        .ok_or_else(|| io::Error::other("mach-o truncated u64"))?;
    Ok(u64::from_le_bytes(slice.try_into().unwrap()))
}

impl MachO64 {
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let mut bytes = Vec::new();
        File::open(path)?.read_to_end(&mut bytes)?;
        Self::parse(&bytes)
    }

    pub fn parse(raw: &[u8]) -> io::Result<Self> {
        let magic = read_u32_le(raw, 0)?;
        let slice = if magic == FAT_MAGIC || magic == FAT_CIGAM {
            let nfat = read_u32_be(raw, 4)? as usize;
            let mut found = None;
            for i in 0..nfat {
                let off = 8 + i * 20;
                let cputype = read_u32_be(raw, off)?;
                let file_off = read_u32_be(raw, off + 8)? as usize;
                let size = read_u32_be(raw, off + 12)? as usize;
                if cputype == CPU_TYPE_ARM64 {
                    found = Some(
                        raw.get(file_off..file_off + size)
                            .ok_or_else(|| io::Error::other("fat slice out of bounds"))?,
                    );
                    break;
                }
            }
            found.ok_or_else(|| io::Error::other("no arm64 slice in fat Mach-O"))?
        } else {
            raw
        };

        let magic = read_u32_le(slice, 0)?;
        if magic != MH_MAGIC_64 {
            return Err(io::Error::other(format!("not a 64-bit Mach-O (magic {magic:#x})")));
        }
        let cputype = read_u32_le(slice, 4)?;
        if cputype != CPU_TYPE_ARM64 {
            return Err(io::Error::other(format!("unsupported cputype {cputype:#x}, expected ARM64")));
        }
        let filetype = read_u32_le(slice, 12)?;
        let ncmds = read_u32_le(slice, 16)? as usize;

        let mut segments = Vec::new();
        let mut entry_va = None;
        let mut entry_offset = None;
        let mut dylinker = None;
        let mut text_vmaddr = 0u64;

        let mut cursor = 32usize; // sizeof(mach_header_64)
        for _ in 0..ncmds {
            let cmd = read_u32_le(slice, cursor)?;
            let cmdsize = read_u32_le(slice, cursor + 4)? as usize;
            if cmdsize < 8 || cursor + cmdsize > slice.len() {
                return Err(io::Error::other("invalid Mach-O load command size"));
            }
            match cmd {
                LC_SEGMENT_64 => {
                    let name_raw = &slice[cursor + 8..cursor + 24];
                    let end = name_raw.iter().position(|&b| b == 0).unwrap_or(16);
                    let name = String::from_utf8_lossy(&name_raw[..end]).to_string();
                    let vmaddr = read_u64_le(slice, cursor + 24)?;
                    let vmsize = read_u64_le(slice, cursor + 32)?;
                    let fileoff = read_u64_le(slice, cursor + 40)?;
                    let filesize = read_u64_le(slice, cursor + 48)?;
                    let initprot = read_u32_le(slice, cursor + 60)?;
                    if name == "__TEXT" {
                        text_vmaddr = vmaddr;
                    }
                    let foff = fileoff as usize;
                    let fsz = filesize as usize;
                    let data = if fsz > 0 {
                        slice
                            .get(foff..foff + fsz)
                            .ok_or_else(|| io::Error::other(format!("segment {name} out of bounds")))?
                            .to_vec()
                    } else {
                        Vec::new()
                    };
                    segments.push(Segment64 {
                        name,
                        vmaddr,
                        vmsize,
                        fileoff,
                        filesize,
                        initprot,
                        data,
                    });
                }
                LC_MAIN => {
                    entry_offset = Some(read_u64_le(slice, cursor + 8)?);
                }
                LC_UNIXTHREAD => {
                    // ARM_THREAD_STATE64: flavor(u32)=6, count(u32)=68, x[0..29], fp(29), lr(30), sp(31), pc(32)
                    // pc is at offset 8 (cmd+cmdsize) + 8 (flavor+count) + 32*8 = 272
                    if cmdsize >= 280 {
                        entry_va = Some(read_u64_le(slice, cursor + 16 + 32 * 8)?);
                    }
                }
                LC_LOAD_DYLINKER => {
                    let str_off = read_u32_le(slice, cursor + 8)? as usize;
                    if str_off < cmdsize {
                        let s = &slice[cursor + str_off..cursor + cmdsize];
                        let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
                        dylinker = Some(String::from_utf8_lossy(&s[..end]).to_string());
                    }
                }
                _ => {}
            }
            cursor += cmdsize;
        }

        if entry_va.is_none() {
            if let Some(off) = entry_offset {
                entry_va = Some(text_vmaddr.wrapping_add(off));
            }
        }

        Ok(Self {
            filetype,
            segments,
            entry_va,
            entry_offset,
            dylinker,
            text_vmaddr,
        })
    }

    /// Maps all non-__PAGEZERO segments into `mem` with an optional `slide`, returning `(header_va, entry_va)`.
    pub fn load_into(&self, mem: &mut Memory, slide: u64) -> io::Result<(u64, u64)> {
        let mut header_va = self.text_vmaddr.wrapping_add(slide);
        for seg in &self.segments {
            if seg.name == "__PAGEZERO" || seg.vmsize == 0 {
                continue;
            }
            let va = seg.vmaddr.wrapping_add(slide);
            if seg.name == "__TEXT" {
                header_va = va;
            }
            let prot = darwin_prot(seg.initprot);
            let aligned_size = ((seg.vmsize as usize) + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
            mem.map_anon(va, aligned_size as u64, prot)
                .map_err(io::Error::other)?;
            if !seg.data.is_empty() {
                mem.write_raw(va, &seg.data)
                    .map_err(|f| io::Error::other(format!("load segment {}: {f:?}", seg.name)))?;
            }
        }
        let entry = self
            .entry_va
            .ok_or_else(|| io::Error::other("Mach-O has no entry point"))?
            .wrapping_add(slide);
        Ok((header_va, entry))
    }
}

fn darwin_prot(prot: u32) -> u8 {
    let mut p = 0u8;
    if prot & 1 != 0 {
        p |= PROT_R;
    }
    if prot & 2 != 0 {
        p |= PROT_W;
    }
    if prot & 4 != 0 {
        p |= PROT_X;
    }
    if p == 0 { PROT_R } else { p }
}

/// Metadata parsed from an Apple `dyld_shared_cache_arm64` header.
#[derive(Debug, Clone)]
pub struct SharedCacheMapping {
    pub address: u64,
    pub size: u64,
    pub file_offset: u64,
    pub init_prot: u32,
}

#[derive(Debug, Clone)]
pub struct SharedCacheInfo {
    pub magic: String,
    pub base_address: u64,
    pub mappings: Vec<SharedCacheMapping>,
    pub file_size: u64,
}

/// Parses and lazily maps an iPhone 8 `dyld_shared_cache_arm64` into `mem` via copy-on-write 16 KiB pages.
pub fn map_shared_cache(path: &Path, mem: &mut Memory) -> io::Result<SharedCacheInfo> {
    let mut file = File::open(path)?;
    let file_size = file.metadata()?.len();
    let mut hdr = [0u8; 256];
    file.read_exact(&mut hdr)?;
    let end = hdr[0..16].iter().position(|&b| b == 0).unwrap_or(16);
    let magic = String::from_utf8_lossy(&hdr[..end]).to_string();
    if !magic.starts_with("dyld_v1") {
        return Err(io::Error::other(format!("unexpected dyld shared cache magic: {magic:?}")));
    }
    let mapping_offset = read_u32_le(&hdr, 16)? as usize;
    let mapping_count = read_u32_le(&hdr, 20)? as usize;
    if mapping_count == 0 || mapping_count > 16 {
        return Err(io::Error::other(format!("invalid mappingCount: {mapping_count}")));
    }

    let mut map_buf = vec![0u8; mapping_count * 32];
    {
        use std::io::{Seek, SeekFrom};
        file.seek(SeekFrom::Start(mapping_offset as u64))?;
        file.read_exact(&mut map_buf)?;
    }

    let shared_file = Arc::new(file);
    let mut mappings = Vec::with_capacity(mapping_count);
    for i in 0..mapping_count {
        let base = i * 32;
        let address = read_u64_le(&map_buf, base)?;
        let size = read_u64_le(&map_buf, base + 8)?;
        let file_offset = read_u64_le(&map_buf, base + 16)?;
        let init_prot = read_u32_le(&map_buf, base + 28)?;
        let prot = darwin_prot(init_prot);
        mem.map_file_cow(address, size, prot, Arc::clone(&shared_file), file_offset, size)
            .map_err(io::Error::other)?;
        mappings.push(SharedCacheMapping {
            address,
            size,
            file_offset,
            init_prot,
        });
    }

    let base_address = mappings[0].address;
    Ok(SharedCacheInfo {
        magic,
        base_address,
        mappings,
        file_size,
    })
}
