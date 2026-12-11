use a64cpu::mem::{Memory, PageInitFn, PAGE_SIZE, PROT_R, PROT_W, PROT_X};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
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
    pub cache_file: Arc<File>,
    pub images: Vec<(String, u64)>,
}

impl SharedCacheInfo {
    pub fn va_to_file_offset(&self, va: u64) -> Option<u64> {
        for m in &self.mappings {
            if va >= m.address && va < m.address.saturating_add(m.size) {
                return Some(m.file_offset + (va - m.address));
            }
        }
        None
    }

    pub fn find_image(&self, path_or_suffix: &str) -> Option<u64> {
        if let Some((_, va)) = self.images.iter().find(|(p, _)| p == path_or_suffix) {
            return Some(*va);
        }
        self.images
            .iter()
            .find(|(p, _)| p.ends_with(path_or_suffix))
            .map(|(_, va)| *va)
    }

    /// Resolves an exported symbol address from a dylib's `LC_SYMTAB` inside the shared cache.
    pub fn find_symbol(&self, image_path_or_suffix: &str, symbol: &str) -> Option<u64> {
        let img_va = self.find_image(image_path_or_suffix)?;
        let foff = self.va_to_file_offset(img_va)?;
        let mut mh = vec![0u8; 32768];
        self.cache_file.read_at(&mut mh, foff).ok()?;
        let ncmds = read_u32_le(&mh, 16).ok()? as usize;
        let mut cur = 32usize;
        let mut symoff = 0u32;
        let mut nsyms = 0u32;
        let mut stroff = 0u32;
        let mut strsize = 0u32;
        for _ in 0..ncmds {
            if cur + 8 > mh.len() {
                break;
            }
            let cmd = read_u32_le(&mh, cur).ok()?;
            let cmdsize = read_u32_le(&mh, cur + 4).ok()? as usize;
            if cmd == 0x02 && cur + 24 <= mh.len() {
                symoff = read_u32_le(&mh, cur + 8).ok()?;
                nsyms = read_u32_le(&mh, cur + 12).ok()?;
                stroff = read_u32_le(&mh, cur + 16).ok()?;
                strsize = read_u32_le(&mh, cur + 20).ok()?;
                break;
            }
            cur += cmdsize;
        }
        if nsyms == 0 || strsize == 0 {
            return None;
        }
        let mut strtab = vec![0u8; strsize as usize];
        self.cache_file.read_at(&mut strtab, stroff as u64).ok()?;
        let mut symtab = vec![0u8; (nsyms as usize) * 16];
        self.cache_file.read_at(&mut symtab, symoff as u64).ok()?;
        let target = symbol.as_bytes();
        for i in 0..(nsyms as usize) {
            let off = i * 16;
            let n_strx = read_u32_le(&symtab, off).ok()? as usize;
            let n_val = read_u64_le(&symtab, off + 8).ok()?;
            if n_val != 0 && n_strx < strtab.len() {
                let tail = &strtab[n_strx..];
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                if &tail[..end] == target {
                    return Some(n_val);
                }
            }
        }
        None
    }
}

struct SlideInfo2 {
    data_map_base: u64,
    page_size: usize,
    page_starts: Vec<u16>,
    page_extras: Vec<u16>,
    delta_mask: u64,
    delta_shift: u32,
    value_add: u64,
}

impl SlideInfo2 {
    fn parse(file: &File, slide_off: u64, slide_sz: u64, data_map_base: u64) -> io::Result<Option<Self>> {
        if slide_off == 0 || slide_sz < 40 {
            return Ok(None);
        }
        let mut buf = vec![0u8; slide_sz as usize];
        file.read_at(&mut buf, slide_off)?;
        let version = read_u32_le(&buf, 0)?;
        if version != 2 {
            return Err(io::Error::other(format!(
                "unsupported dyld_shared_cache slide_info version {version} (expected 2)"
            )));
        }
        let page_size = read_u32_le(&buf, 4)? as usize;
        let starts_off = read_u32_le(&buf, 8)? as usize;
        let starts_cnt = read_u32_le(&buf, 12)? as usize;
        let extras_off = read_u32_le(&buf, 16)? as usize;
        let extras_cnt = read_u32_le(&buf, 20)? as usize;
        let delta_mask = read_u64_le(&buf, 24)?;
        let value_add = read_u64_le(&buf, 32)?;
        if page_size == 0 || (PAGE_SIZE % page_size) != 0 || delta_mask == 0 {
            return Err(io::Error::other(format!(
                "invalid slide_info2 geometry: page_size={page_size} delta_mask={delta_mask:#x}"
            )));
        }
        let mut page_starts = Vec::with_capacity(starts_cnt);
        for i in 0..starts_cnt {
            let o = starts_off + i * 2;
            if o + 2 > buf.len() {
                break;
            }
            page_starts.push(u16::from_le_bytes([buf[o], buf[o + 1]]));
        }
        let mut page_extras = Vec::with_capacity(extras_cnt);
        for i in 0..extras_cnt {
            let o = extras_off + i * 2;
            if o + 2 > buf.len() {
                break;
            }
            page_extras.push(u16::from_le_bytes([buf[o], buf[o + 1]]));
        }
        let delta_shift = delta_mask.trailing_zeros().saturating_sub(2);
        Ok(Some(Self {
            data_map_base,
            page_size,
            page_starts,
            page_extras,
            delta_mask,
            delta_shift,
            value_add,
        }))
    }

    fn rebase_subpage(&self, sub: &mut [u8], start_entry: u16) {
        const NO_REBASE: u16 = 0x4000;
        const EXTRA: u16 = 0x8000;
        if start_entry == NO_REBASE {
            return;
        }
        let walk_chain = |sub: &mut [u8], mut off: usize| {
            let value_mask = !self.delta_mask;
            for _ in 0..(sub.len() / 4) {
                if off + 8 > sub.len() {
                    break;
                }
                let raw = u64::from_le_bytes(sub[off..off + 8].try_into().unwrap());
                let delta = ((raw & self.delta_mask) >> self.delta_shift) as usize;
                let mut val = raw & value_mask;
                if val != 0 {
                    val = val.wrapping_add(self.value_add);
                }
                sub[off..off + 8].copy_from_slice(&val.to_le_bytes());
                if delta == 0 {
                    break;
                }
                off = off.saturating_add(delta);
            }
        };

        if (start_entry & EXTRA) == 0 {
            walk_chain(sub, (start_entry as usize) * 4);
        } else {
            let mut idx = (start_entry & 0x3fff) as usize;
            while idx < self.page_extras.len() {
                let entry = self.page_extras[idx];
                walk_chain(sub, ((entry & 0x3fff) as usize) * 4);
                if (entry & EXTRA) != 0 {
                    break;
                }
                idx += 1;
            }
        }
    }

    fn apply_to_16k_page(&self, page_va: u64, page: &mut [u8; PAGE_SIZE]) {
        if page_va < self.data_map_base {
            return;
        }
        let sub_count = PAGE_SIZE / self.page_size;
        for s in 0..sub_count {
            let sub_va = page_va + (s * self.page_size) as u64;
            let idx = ((sub_va - self.data_map_base) / self.page_size as u64) as usize;
            if let Some(&st) = self.page_starts.get(idx) {
                let lo = s * self.page_size;
                let hi = lo + self.page_size;
                self.rebase_subpage(&mut page[lo..hi], st);
            }
        }
    }
}

/// Parses and lazily maps an iPhone 8 `dyld_shared_cache_arm64` into `mem` via copy-on-write 16 KiB pages,
/// automatically unsliding `dyld_cache_slide_info2` pointer chains on writable data pages.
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
    let images_offset = read_u32_le(&hdr, 24)? as usize;
    let images_count = read_u32_le(&hdr, 28)? as usize;
    let slide_info_off = read_u64_le(&hdr, 0x38)?;
    let slide_info_sz = read_u64_le(&hdr, 0x40)?;
    if mapping_count == 0 || mapping_count > 16 {
        return Err(io::Error::other(format!("invalid mappingCount: {mapping_count}")));
    }

    let mut map_buf = vec![0u8; mapping_count * 32];
    file.seek(SeekFrom::Start(mapping_offset as u64))?;
    file.read_exact(&mut map_buf)?;

    let mut raw_images = vec![0u8; images_count * 32];
    if images_count > 0 {
        file.seek(SeekFrom::Start(images_offset as u64))?;
        file.read_exact(&mut raw_images)?;
    }
    let mut images = Vec::with_capacity(images_count);
    let mut path_buf = [0u8; 256];
    for i in 0..images_count {
        let base = i * 32;
        let addr = read_u64_le(&raw_images, base)?;
        let path_off = read_u32_le(&raw_images, base + 24)? as u64;
        if let Ok(n) = file.read_at(&mut path_buf, path_off) {
            let slice = &path_buf[..n];
            let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            let name = String::from_utf8_lossy(&slice[..end]).to_string();
            images.push((name, addr));
        }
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
        let post_init: Option<PageInitFn> = if (init_prot & 2) != 0 && slide_info_off != 0 {
            SlideInfo2::parse(&shared_file, slide_info_off, slide_info_sz, address)?.map(|s| {
                let s = Arc::new(s);
                Arc::new(move |page_va: u64, page: &mut [u8; PAGE_SIZE]| {
                    s.apply_to_16k_page(page_va, page);
                }) as PageInitFn
            })
        } else {
            None
        };
        mem.map_file_cow_with_init(
            address,
            size,
            prot,
            Arc::clone(&shared_file),
            file_offset,
            size,
            post_init,
        )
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
        cache_file: shared_file,
        images,
    })
}
