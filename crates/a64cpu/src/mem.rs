use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

pub const PAGE_SHIFT: u32 = 14;
pub const PAGE_SIZE: usize = 1 << PAGE_SHIFT; // 16384
pub const PAGE_MASK: u64 = (PAGE_SIZE as u64) - 1; // 0x3fff

pub const PROT_R: u8 = 1;
pub const PROT_W: u8 = 2;
pub const PROT_X: u8 = 4;

const TLB_SIZE: usize = 1024;
const TLB_MASK: usize = TLB_SIZE - 1;
const INVALID_VPN: u64 = u64::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    Exec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fault {
    pub addr: u64,
    pub access: Access,
    pub size: u32,
}

pub const TBI_MASK: u64 = 0x00ff_ffff_ffff_ffff;

pub type PageInitFn = Arc<dyn Fn(u64, &mut [u8; PAGE_SIZE]) + Send + Sync>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FastTlbEntry {
    pub tag_read: u64,
    pub tag_write: u64,
    pub host_ptr: *mut u8,
}

impl Default for FastTlbEntry {
    fn default() -> Self {
        Self {
            tag_read: INVALID_VPN,
            tag_write: INVALID_VPN,
            host_ptr: std::ptr::null_mut(),
        }
    }
}

unsafe impl Send for FastTlbEntry {}

#[derive(Clone)]
struct FileBacking {
    file: Arc<File>,
    file_va_start: u64,
    file_offset: u64,
    file_len: u64,
    post_init: Option<PageInitFn>,
}

#[derive(Clone)]
struct Vma {
    start: u64, // page-aligned inclusive
    end: u64,   // page-aligned exclusive
    prot: u8,
    backing: Option<FileBacking>,
}

#[derive(Clone, Copy)]
struct TlbEntry {
    vpn: u64,
    prot: u8,
    slot: u32,
}

impl Default for TlbEntry {
    fn default() -> Self {
        Self {
            vpn: INVALID_VPN,
            prot: 0,
            slot: 0,
        }
    }
}

pub struct Memory {
    /// Sorted, non-overlapping mapped virtual memory areas.
    vmas: Vec<Vma>,
    /// Map from VPN (`addr >> PAGE_SHIFT`) to slot index in `pages`.
    resident: HashMap<u64, u32>,
    /// Pool of resident 16 KiB pages.
    pages: Vec<Option<Box<[u8; PAGE_SIZE]>>>,
    /// Recycled slots in `pages`.
    free_slots: Vec<u32>,
    /// Direct-mapped 1024-entry TLB cache.
    tlb: Box<[TlbEntry; TLB_SIZE]>,
    /// Fast direct-mapped TLB with raw host page pointers for JIT inline memory ops.
    fast_tlb: Box<[FastTlbEntry; TLB_SIZE]>,
    /// Monotonic epoch incremented on any code-page invalidation (unmap/protect/write-to-RX).
    code_epoch: u64,
}

impl Default for Memory {
    fn default() -> Self {
        Self::new()
    }
}

fn align_range(addr: u64, len: u64) -> Result<(u64, u64), String> {
    let start = addr & !PAGE_MASK;
    let raw_end = addr
        .checked_add(len)
        .ok_or_else(|| format!("address range overflow: {addr:#x} + {len:#x}"))?;
    let end = raw_end
        .checked_add(PAGE_MASK)
        .map(|v| v & !PAGE_MASK)
        .ok_or_else(|| format!("page align overflow: {raw_end:#x}"))?;
    Ok((start, end))
}

impl Memory {
    pub fn new() -> Self {
        Self {
            vmas: Vec::new(),
            resident: HashMap::new(),
            pages: Vec::new(),
            free_slots: Vec::new(),
            tlb: Box::new([TlbEntry::default(); TLB_SIZE]),
            fast_tlb: Box::new([FastTlbEntry::default(); TLB_SIZE]),
            code_epoch: 0,
        }
    }

    #[inline(always)]
    pub fn code_epoch(&self) -> u64 {
        self.code_epoch
    }

    #[inline(always)]
    pub fn bump_code_epoch(&mut self) {
        self.code_epoch = self.code_epoch.wrapping_add(1);
    }

    #[inline(always)]
    pub fn fast_tlb_ptr(&self) -> *const FastTlbEntry {
        self.fast_tlb.as_ptr()
    }

    #[inline]
    fn invalidate_tlb(&mut self) {
        for e in self.tlb.iter_mut() {
            e.vpn = INVALID_VPN;
        }
        for fe in self.fast_tlb.iter_mut() {
            fe.tag_read = INVALID_VPN;
            fe.tag_write = INVALID_VPN;
            fe.host_ptr = std::ptr::null_mut();
        }
    }

    fn find_vma_index(&self, addr: u64) -> Option<usize> {
        let idx = self.vmas.partition_point(|v| v.end <= addr);
        if idx < self.vmas.len() && self.vmas[idx].start <= addr {
            Some(idx)
        } else {
            None
        }
    }

    /// Remove any VMAs and resident pages overlapping `[start, end)`.
    fn clear_range(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let mut touched_exec = false;
        let mut new_vmas = Vec::with_capacity(self.vmas.len() + 1);
        for vma in self.vmas.drain(..) {
            if vma.end <= start || vma.start >= end {
                new_vmas.push(vma);
            } else {
                if (vma.prot & PROT_X) != 0 {
                    touched_exec = true;
                }
                if vma.start < start {
                    new_vmas.push(Vma {
                        start: vma.start,
                        end: start,
                        prot: vma.prot,
                        backing: vma.backing.clone(),
                    });
                }
                if vma.end > end {
                    new_vmas.push(Vma {
                        start: end,
                        end: vma.end,
                        prot: vma.prot,
                        backing: vma.backing,
                    });
                }
            }
        }
        self.vmas = new_vmas;

        let vpn_start = start >> PAGE_SHIFT;
        let vpn_end = end >> PAGE_SHIFT;
        let page_count = vpn_end - vpn_start;
        if page_count <= (self.resident.len() as u64) {
            for vpn in vpn_start..vpn_end {
                if let Some(slot) = self.resident.remove(&vpn) {
                    self.pages[slot as usize] = None;
                    self.free_slots.push(slot);
                }
            }
        } else {
            let pages = &mut self.pages;
            let free_slots = &mut self.free_slots;
            self.resident.retain(|&vpn, &mut slot| {
                if vpn >= vpn_start && vpn < vpn_end {
                    pages[slot as usize] = None;
                    free_slots.push(slot);
                    false
                } else {
                    true
                }
            });
        }
        self.invalidate_tlb();
        if touched_exec {
            self.bump_code_epoch();
        }
    }

    fn insert_vma(&mut self, vma: Vma) {
        let idx = self.vmas.partition_point(|v| v.start < vma.start);
        self.vmas.insert(idx, vma);
    }

    pub fn map_anon(&mut self, addr: u64, len: u64, prot: u8) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let (start, end) = align_range(addr, len)?;
        self.clear_range(start, end);
        self.insert_vma(Vma {
            start,
            end,
            prot,
            backing: None,
        });
        Ok(())
    }

    pub fn map_file_cow(
        &mut self,
        addr: u64,
        len: u64,
        prot: u8,
        file: Arc<File>,
        file_offset: u64,
        file_len: u64,
    ) -> Result<(), String> {
        self.map_file_cow_with_init(addr, len, prot, file, file_offset, file_len, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn map_file_cow_with_init(
        &mut self,
        addr: u64,
        len: u64,
        prot: u8,
        file: Arc<File>,
        file_offset: u64,
        file_len: u64,
        post_init: Option<PageInitFn>,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let (start, end) = align_range(addr, len)?;
        self.clear_range(start, end);
        self.insert_vma(Vma {
            start,
            end,
            prot,
            backing: Some(FileBacking {
                file,
                file_va_start: addr,
                file_offset,
                file_len,
                post_init,
            }),
        });
        Ok(())
    }

    pub fn unmap(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        if let Ok((start, end)) = align_range(addr, len) {
            self.clear_range(start, end);
        }
    }

    pub fn protect(&mut self, addr: u64, len: u64, prot: u8) -> bool {
        if len == 0 {
            return true;
        }
        let Ok((start, end)) = align_range(addr, len) else {
            return false;
        };
        // Verify full coverage across [start, end) with no gaps.
        let mut cursor = start;
        let first = self.vmas.partition_point(|v| v.end <= start);
        for vma in &self.vmas[first..] {
            if vma.start > cursor {
                return false;
            }
            if vma.end >= end {
                cursor = end;
                break;
            }
            cursor = vma.end;
        }
        if cursor < end {
            return false;
        }

        let mut touched_exec = (prot & PROT_X) != 0;
        let mut new_vmas = Vec::with_capacity(self.vmas.len() + 2);
        for vma in self.vmas.drain(..) {
            if vma.end <= start || vma.start >= end {
                new_vmas.push(vma);
            } else {
                if (vma.prot & PROT_X) != 0 {
                    touched_exec = true;
                }
                if vma.start < start {
                    new_vmas.push(Vma {
                        start: vma.start,
                        end: start,
                        prot: vma.prot,
                        backing: vma.backing.clone(),
                    });
                }
                let mid_start = vma.start.max(start);
                let mid_end = vma.end.min(end);
                new_vmas.push(Vma {
                    start: mid_start,
                    end: mid_end,
                    prot,
                    backing: vma.backing.clone(),
                });
                if vma.end > end {
                    new_vmas.push(Vma {
                        start: end,
                        end: vma.end,
                        prot: vma.prot,
                        backing: vma.backing,
                    });
                }
            }
        }
        self.vmas = new_vmas;
        self.invalidate_tlb();
        if touched_exec {
            self.bump_code_epoch();
        }
        true
    }

    pub fn is_mapped(&self, addr: u64) -> bool {
        self.find_vma_index(addr).is_some()
    }

    pub fn is_range_free(&self, addr: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let Ok((start, end)) = align_range(addr, len) else {
            return false;
        };
        let idx = self.vmas.partition_point(|v| v.end <= start);
        idx >= self.vmas.len() || self.vmas[idx].start >= end
    }

    pub fn find_free_range(
        &self,
        cursor: u64,
        min_addr: u64,
        max_addr: u64,
        len: u64,
        align_mask: u64,
    ) -> Option<u64> {
        let aligned = len.max(1).checked_add(PAGE_MASK)? & !PAGE_MASK;
        let mask = align_mask | PAGE_MASK;
        let scan = |from: u64, limit: u64| -> Option<u64> {
            let mut cand = from.checked_add(mask)? & !mask;
            let mut idx = self.vmas.partition_point(|v| v.end <= cand);
            loop {
                let cand_end = cand.checked_add(aligned)?;
                if cand_end > limit {
                    return None;
                }
                if idx >= self.vmas.len() || self.vmas[idx].start >= cand_end {
                    return Some(cand);
                }
                cand = self.vmas[idx].end.checked_add(mask)? & !mask;
                while idx < self.vmas.len() && self.vmas[idx].end <= cand {
                    idx += 1;
                }
            }
        };
        let start = cursor.max(min_addr);
        if let Some(va) = scan(start, max_addr) {
            return Some(va);
        }
        if start > min_addr {
            return scan(min_addr, max_addr);
        }
        None
    }

    pub fn alloc_anon_range(
        &mut self,
        cursor: &mut u64,
        min_addr: u64,
        max_addr: u64,
        len: u64,
        align_mask: u64,
        prot: u8,
    ) -> Option<u64> {
        let aligned = len.max(1).checked_add(PAGE_MASK)? & !PAGE_MASK;
        let va = self.find_free_range(*cursor, min_addr, max_addr, aligned, align_mask)?;
        self.map_anon(va, aligned, prot).ok()?;
        let next = va.saturating_add(aligned).saturating_add(PAGE_SIZE as u64);
        *cursor = if next >= max_addr { min_addr } else { next };
        Some(va)
    }

    pub fn resident_pages(&self) -> usize {
        self.resident.len()
    }

    fn alloc_page_for_vma(&mut self, vpn: u64, vma_idx: usize) -> u32 {
        let mut buf = Box::new([0u8; PAGE_SIZE]);
        let page_va = vpn << PAGE_SHIFT;
        if let Some(ref fb) = self.vmas[vma_idx].backing {
            let page_end = page_va + (PAGE_SIZE as u64);
            let file_va_end = fb.file_va_start.saturating_add(fb.file_len);
            let ov_start = page_va.max(fb.file_va_start);
            let ov_end = page_end.min(file_va_end);
            if ov_start < ov_end {
                let dst_off = (ov_start - page_va) as usize;
                let mut rem = (ov_end - ov_start) as usize;
                let mut foff = fb.file_offset + (ov_start - fb.file_va_start);
                let mut pos = dst_off;
                while rem > 0 {
                    match fb.file.read_at(&mut buf[pos..pos + rem], foff) {
                        Ok(0) => break,
                        Ok(n) => {
                            pos += n;
                            foff += n as u64;
                            rem -= n;
                        }
                        Err(_) => break,
                    }
                }
            }
            if let Some(ref post_init) = fb.post_init {
                post_init(page_va, &mut buf);
            }
        }
        let slot = if let Some(s) = self.free_slots.pop() {
            self.pages[s as usize] = Some(buf);
            s
        } else {
            let s = self.pages.len() as u32;
            self.pages.push(Some(buf));
            s
        };
        self.resident.insert(vpn, slot);
        slot
    }

    #[inline(always)]
    fn resolve_page(
        &mut self,
        addr: u64,
        need_prot: u8,
        access: Access,
        size: u32,
        check_prot: bool,
    ) -> Result<u32, Fault> {
        // ARMv8 TCR_EL1.TBI0 = 1: ignore top byte [63:56] on data loads/stores.
        let eff_addr = if matches!(access, Access::Exec) {
            addr
        } else {
            addr & TBI_MASK
        };
        let vpn = eff_addr >> PAGE_SHIFT;
        let tlb_idx = (vpn as usize) & TLB_MASK;
        let entry = self.tlb[tlb_idx];
        if entry.vpn == vpn {
            if !check_prot || (entry.prot & need_prot) == need_prot {
                if matches!(access, Access::Write) && (entry.prot & PROT_X) != 0 {
                    self.bump_code_epoch();
                }
                return Ok(entry.slot);
            }
            return Err(Fault { addr, access, size });
        }
        self.resolve_page_slow(addr, eff_addr, vpn, tlb_idx, need_prot, access, size, check_prot)
    }

    #[cold]
    #[allow(clippy::too_many_arguments)]
    fn resolve_page_slow(
        &mut self,
        orig_addr: u64,
        eff_addr: u64,
        vpn: u64,
        tlb_idx: usize,
        need_prot: u8,
        access: Access,
        size: u32,
        check_prot: bool,
    ) -> Result<u32, Fault> {
        let Some(vma_idx) = self.find_vma_index(eff_addr) else {
            return Err(Fault { addr: orig_addr, access, size });
        };
        let vma_prot = self.vmas[vma_idx].prot;
        if check_prot && (vma_prot & need_prot) != need_prot {
            return Err(Fault { addr: orig_addr, access, size });
        }
        let slot = if let Some(&s) = self.resident.get(&vpn) {
            s
        } else {
            self.alloc_page_for_vma(vpn, vma_idx)
        };
        if matches!(access, Access::Write) && (vma_prot & PROT_X) != 0 {
            self.bump_code_epoch();
        }
        let host_ptr = self.pages[slot as usize].as_mut().unwrap().as_mut_ptr();
        self.tlb[tlb_idx] = TlbEntry {
            vpn,
            prot: vma_prot,
            slot,
        };
        self.fast_tlb[tlb_idx] = FastTlbEntry {
            tag_read: if (vma_prot & PROT_R) != 0 { vpn } else { INVALID_VPN },
            // Never allow JIT direct writes into PROT_X pages so code_epoch stays exact.
            tag_write: if (vma_prot & PROT_W) != 0 && (vma_prot & PROT_X) == 0 {
                vpn
            } else {
                INVALID_VPN
            },
            host_ptr,
        };
        Ok(slot)
    }

    fn read_slice_impl(&mut self, addr: u64, out: &mut [u8], check_prot: bool) -> Result<(), Fault> {
        let mut cur = addr;
        let mut off = 0usize;
        let total = out.len();
        while off < total {
            let page_off = (cur & PAGE_MASK) as usize;
            let chunk = (PAGE_SIZE - page_off).min(total - off);
            let slot = self.resolve_page(cur, PROT_R, Access::Read, chunk as u32, check_prot)?;
            let page = self.pages[slot as usize].as_ref().unwrap();
            out[off..off + chunk].copy_from_slice(&page[page_off..page_off + chunk]);
            cur = cur.wrapping_add(chunk as u64);
            off += chunk;
        }
        Ok(())
    }

    fn write_slice_impl(
        &mut self,
        addr: u64,
        data: &[u8],
        check_prot: bool,
    ) -> Result<(), Fault> {
        let mut cur = addr;
        let mut off = 0usize;
        let total = data.len();
        while off < total {
            let page_off = (cur & PAGE_MASK) as usize;
            let chunk = (PAGE_SIZE - page_off).min(total - off);
            let slot = self.resolve_page(cur, PROT_W, Access::Write, chunk as u32, check_prot)?;
            let page = self.pages[slot as usize].as_mut().unwrap();
            page[page_off..page_off + chunk].copy_from_slice(&data[off..off + chunk]);
            cur = cur.wrapping_add(chunk as u64);
            off += chunk;
        }
        Ok(())
    }

    pub fn write_raw(&mut self, addr: u64, bytes: &[u8]) -> Result<(), Fault> {
        self.write_slice_impl(addr, bytes, false)
    }

    pub fn read_raw(&mut self, addr: u64, out: &mut [u8]) -> Result<(), Fault> {
        self.read_slice_impl(addr, out, false)
    }

    pub fn read_bytes(&mut self, addr: u64, out: &mut [u8]) -> Result<(), Fault> {
        self.read_slice_impl(addr, out, true)
    }

    pub fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<(), Fault> {
        self.write_slice_impl(addr, data, true)
    }

    pub fn read_cstr(&mut self, addr: u64, max_len: usize) -> Result<Vec<u8>, Fault> {
        let mut out = Vec::new();
        let mut cur = addr;
        while out.len() < max_len {
            let page_off = (cur & PAGE_MASK) as usize;
            let avail = (PAGE_SIZE - page_off).min(max_len - out.len());
            let slot = self.resolve_page(cur, PROT_R, Access::Read, 1, true)?;
            let page = self.pages[slot as usize].as_ref().unwrap();
            let slice = &page[page_off..page_off + avail];
            if let Some(pos) = slice.iter().position(|&b| b == 0) {
                out.extend_from_slice(&slice[..pos]);
                return Ok(out);
            }
            out.extend_from_slice(slice);
            cur = cur.wrapping_add(avail as u64);
        }
        Ok(out)
    }

    #[inline(always)]
    pub fn fetch32(&mut self, pc: u64) -> Result<u32, Fault> {
        if (pc & 3) != 0 {
            return Err(Fault {
                addr: pc,
                access: Access::Exec,
                size: 4,
            });
        }
        let slot = self.resolve_page(pc, PROT_X, Access::Exec, 4, true)?;
        let off = (pc & PAGE_MASK) as usize;
        let page = self.pages[slot as usize].as_ref().unwrap();
        Ok(u32::from_le_bytes([
            page[off],
            page[off + 1],
            page[off + 2],
            page[off + 3],
        ]))
    }

    #[inline(always)]
    pub fn read8(&mut self, addr: u64) -> Result<u8, Fault> {
        let slot = self.resolve_page(addr, PROT_R, Access::Read, 1, true)?;
        let off = (addr & PAGE_MASK) as usize;
        Ok(self.pages[slot as usize].as_ref().unwrap()[off])
    }

    #[inline(always)]
    pub fn read16(&mut self, addr: u64) -> Result<u16, Fault> {
        let off = (addr & PAGE_MASK) as usize;
        if off + 2 <= PAGE_SIZE {
            let slot = self.resolve_page(addr, PROT_R, Access::Read, 2, true)?;
            let page = self.pages[slot as usize].as_ref().unwrap();
            Ok(u16::from_le_bytes([page[off], page[off + 1]]))
        } else {
            let mut buf = [0u8; 2];
            self.read_bytes(addr, &mut buf)?;
            Ok(u16::from_le_bytes(buf))
        }
    }

    #[inline(always)]
    pub fn read32(&mut self, addr: u64) -> Result<u32, Fault> {
        let off = (addr & PAGE_MASK) as usize;
        if off + 4 <= PAGE_SIZE {
            let slot = self.resolve_page(addr, PROT_R, Access::Read, 4, true)?;
            let page = self.pages[slot as usize].as_ref().unwrap();
            Ok(u32::from_le_bytes([
                page[off],
                page[off + 1],
                page[off + 2],
                page[off + 3],
            ]))
        } else {
            let mut buf = [0u8; 4];
            self.read_bytes(addr, &mut buf)?;
            Ok(u32::from_le_bytes(buf))
        }
    }

    #[inline(always)]
    pub fn read64(&mut self, addr: u64) -> Result<u64, Fault> {
        let off = (addr & PAGE_MASK) as usize;
        if off + 8 <= PAGE_SIZE {
            let slot = self.resolve_page(addr, PROT_R, Access::Read, 8, true)?;
            let page = self.pages[slot as usize].as_ref().unwrap();
            Ok(u64::from_le_bytes([
                page[off],
                page[off + 1],
                page[off + 2],
                page[off + 3],
                page[off + 4],
                page[off + 5],
                page[off + 6],
                page[off + 7],
            ]))
        } else {
            let mut buf = [0u8; 8];
            self.read_bytes(addr, &mut buf)?;
            Ok(u64::from_le_bytes(buf))
        }
    }

    #[inline(always)]
    pub fn read128(&mut self, addr: u64) -> Result<u128, Fault> {
        let off = (addr & PAGE_MASK) as usize;
        if off + 16 <= PAGE_SIZE {
            let slot = self.resolve_page(addr, PROT_R, Access::Read, 16, true)?;
            let page = self.pages[slot as usize].as_ref().unwrap();
            let mut buf = [0u8; 16];
            buf.copy_from_slice(&page[off..off + 16]);
            Ok(u128::from_le_bytes(buf))
        } else {
            let mut buf = [0u8; 16];
            self.read_bytes(addr, &mut buf)?;
            Ok(u128::from_le_bytes(buf))
        }
    }

    #[inline(always)]
    pub fn write8(&mut self, addr: u64, val: u8) -> Result<(), Fault> {
        let slot = self.resolve_page(addr, PROT_W, Access::Write, 1, true)?;
        let off = (addr & PAGE_MASK) as usize;
        self.pages[slot as usize].as_mut().unwrap()[off] = val;
        Ok(())
    }

    #[inline(always)]
    pub fn write16(&mut self, addr: u64, val: u16) -> Result<(), Fault> {
        let off = (addr & PAGE_MASK) as usize;
        let bytes = val.to_le_bytes();
        if off + 2 <= PAGE_SIZE {
            let slot = self.resolve_page(addr, PROT_W, Access::Write, 2, true)?;
            let page = self.pages[slot as usize].as_mut().unwrap();
            page[off..off + 2].copy_from_slice(&bytes);
            Ok(())
        } else {
            self.write_bytes(addr, &bytes)
        }
    }

    #[inline(always)]
    pub fn write32(&mut self, addr: u64, val: u32) -> Result<(), Fault> {
        let off = (addr & PAGE_MASK) as usize;
        let bytes = val.to_le_bytes();
        if off + 4 <= PAGE_SIZE {
            let slot = self.resolve_page(addr, PROT_W, Access::Write, 4, true)?;
            let page = self.pages[slot as usize].as_mut().unwrap();
            page[off..off + 4].copy_from_slice(&bytes);
            Ok(())
        } else {
            self.write_bytes(addr, &bytes)
        }
    }

    #[inline(always)]
    pub fn write64(&mut self, addr: u64, val: u64) -> Result<(), Fault> {
        let off = (addr & PAGE_MASK) as usize;
        let bytes = val.to_le_bytes();
        if off + 8 <= PAGE_SIZE {
            let slot = self.resolve_page(addr, PROT_W, Access::Write, 8, true)?;
            let page = self.pages[slot as usize].as_mut().unwrap();
            page[off..off + 8].copy_from_slice(&bytes);
            Ok(())
        } else {
            self.write_bytes(addr, &bytes)
        }
    }

    #[inline(always)]
    pub fn write128(&mut self, addr: u64, val: u128) -> Result<(), Fault> {
        let off = (addr & PAGE_MASK) as usize;
        let bytes = val.to_le_bytes();
        if off + 16 <= PAGE_SIZE {
            let slot = self.resolve_page(addr, PROT_W, Access::Write, 16, true)?;
            let page = self.pages[slot as usize].as_mut().unwrap();
            page[off..off + 16].copy_from_slice(&bytes);
            Ok(())
        } else {
            self.write_bytes(addr, &bytes)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_anon_rw_and_cross_page() {
        let mut mem = Memory::new();
        mem.map_anon(0x1_0000_0000, (PAGE_SIZE * 2) as u64, PROT_R | PROT_W)
            .unwrap();
        assert_eq!(mem.resident_pages(), 0);
        assert!(mem.is_mapped(0x1_0000_0000));
        assert!(mem.is_mapped(0x1_0000_0000 + (PAGE_SIZE as u64) * 2 - 1));
        assert!(!mem.is_mapped(0x1_0000_0000 + (PAGE_SIZE as u64) * 2));

        // Cross-page u64 write/read
        let boundary = 0x1_0000_0000 + (PAGE_SIZE as u64) - 3;
        mem.write64(boundary, 0x0123_4567_89ab_cdef).unwrap();
        assert_eq!(mem.resident_pages(), 2);
        assert_eq!(mem.read64(boundary).unwrap(), 0x0123_4567_89ab_cdef);

        // Cross-page u128
        let b128 = 0x1_0000_0000 + (PAGE_SIZE as u64) - 7;
        mem.write128(b128, 0xdead_beef_cafe_babe_0123_4567_89ab_cdef)
            .unwrap();
        assert_eq!(
            mem.read128(b128).unwrap(),
            0xdead_beef_cafe_babe_0123_4567_89ab_cdef
        );
    }

    #[test]
    fn test_protect_and_faults() {
        let mut mem = Memory::new();
        let base = 0x2_0000_0000;
        mem.map_anon(base, (PAGE_SIZE * 3) as u64, PROT_R | PROT_W)
            .unwrap();
        mem.write32(base + 0x10, 0xd503_201f).unwrap();
        // Not executable yet
        assert_eq!(
            mem.fetch32(base + 0x10),
            Err(Fault {
                addr: base + 0x10,
                access: Access::Exec,
                size: 4
            })
        );
        // Protect middle and first page as R|X
        assert!(mem.protect(base, (PAGE_SIZE * 2) as u64, PROT_R | PROT_X));
        assert_eq!(mem.fetch32(base + 0x10).unwrap(), 0xd503_201f);
        // Misaligned fetch fails
        assert_eq!(
            mem.fetch32(base + 0x12),
            Err(Fault {
                addr: base + 0x12,
                access: Access::Exec,
                size: 4
            })
        );
        // Writing to R|X page fails via write32, succeeds via write_raw
        assert!(mem.write32(base + 0x10, 0).is_err());
        mem.write_raw(base + 0x10, &0x1122_3344u32.to_le_bytes())
            .unwrap();
        assert_eq!(mem.read32(base + 0x10).unwrap(), 0x1122_3344);
        // Protect unmapped range returns false
        assert!(!mem.protect(base + (PAGE_SIZE as u64) * 2, (PAGE_SIZE * 2) as u64, PROT_R));
    }

    #[test]
    fn test_file_cow_lazy() {
        let tmp = std::env::temp_dir().join("a64cpu_test_cow.bin");
        {
            let mut f = File::create(&tmp).unwrap();
            let mut data = vec![0u8; PAGE_SIZE * 2];
            for (i, b) in data.iter_mut().enumerate() {
                *b = (i.wrapping_mul(31) & 0xff) as u8;
            }
            f.write_all(&data).unwrap();
        }
        let f = Arc::new(File::open(&tmp).unwrap());
        let mut mem = Memory::new();
        // Simulate huge 1.2 GiB mapping backed by file
        let base = 0x1_8000_0000u64;
        mem.map_file_cow(base, 1_200_000_000, PROT_R | PROT_W, f.clone(), 0, (PAGE_SIZE * 2) as u64)
            .unwrap();
        assert_eq!(mem.resident_pages(), 0);
        // Read first page
        assert_eq!(mem.read8(base + 5).unwrap(), (5 * 31) as u8);
        assert_eq!(mem.resident_pages(), 1);
        // COW write modifies RAM only, not file
        mem.write8(base + 5, 0xaa).unwrap();
        assert_eq!(mem.read8(base + 5).unwrap(), 0xaa);
        let mut file_byte = [0u8; 1];
        f.read_at(&mut file_byte, 5).unwrap();
        assert_eq!(file_byte[0], (5 * 31) as u8);
        // Beyond file_len is zero-padded
        assert_eq!(mem.read64(base + (PAGE_SIZE as u64) * 5).unwrap(), 0);
        assert_eq!(mem.resident_pages(), 2);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_read_cstr_and_unmap() {
        let mut mem = Memory::new();
        let base = 0x4000_0000;
        mem.map_anon(base, (PAGE_SIZE * 2) as u64, PROT_R | PROT_W)
            .unwrap();
        let s = b"hello world\0trailing";
        let start = base + (PAGE_SIZE as u64) - 4;
        mem.write_bytes(start, s).unwrap();
        assert_eq!(mem.read_cstr(start, 64).unwrap(), b"hello world");
        assert_eq!(mem.read_cstr(start, 5).unwrap(), b"hello");

        mem.unmap(base, PAGE_SIZE as u64);
        assert!(!mem.is_mapped(base));
        assert!(mem.is_mapped(base + PAGE_SIZE as u64));
        assert_eq!(mem.resident_pages(), 1);
    }

    #[test]
    fn test_tbi0_and_page_post_init() {
        let mut mem = Memory::new();
        let base = 0x1_8000_0000u64;
        mem.map_anon(base, PAGE_SIZE as u64, PROT_R | PROT_W).unwrap();
        // Tagged data pointer (top byte 0xab) writes & reads the same untagged address.
        let tagged = 0xab00_0000_0000_0000u64 | (base + 0x40);
        mem.write64(tagged, 0x1122_3344_5566_7788).unwrap();
        assert_eq!(mem.read64(base + 0x40).unwrap(), 0x1122_3344_5566_7788);
        assert_eq!(mem.read64(tagged).unwrap(), 0x1122_3344_5566_7788);
        // Instruction fetch must NOT ignore top byte.
        assert!(mem.fetch32(tagged).is_err());

        // File COW post-init hook runs once on first page fault.
        let tmp = std::env::temp_dir().join("a64cpu_test_post_init.bin");
        std::fs::write(&tmp, vec![0x01u8; PAGE_SIZE]).unwrap();
        let f = Arc::new(File::open(&tmp).unwrap());
        let init: PageInitFn = Arc::new(|_va, page| {
            page[0..8].copy_from_slice(&0xcafe_babe_dead_beefu64.to_le_bytes());
        });
        mem.map_file_cow_with_init(0x2_0000_0000, PAGE_SIZE as u64, PROT_R | PROT_W, f, 0, PAGE_SIZE as u64, Some(init))
            .unwrap();
        assert_eq!(mem.read64(0x2_0000_0000).unwrap(), 0xcafe_babe_dead_beef);
        assert_eq!(mem.read8(0x2_0000_0008).unwrap(), 0x01);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_alloc_anon_range_skips_partial_hole_and_wraps() {
        let mut mem = Memory::new();
        let min_addr = 0x2_0000_0000u64;
        let max_addr = min_addr + (PAGE_SIZE as u64) * 16;

        // Place a live page at offset +1 page (leaving a 1-page hole at min_addr).
        let live_va = min_addr + PAGE_SIZE as u64;
        mem.map_anon(live_va, PAGE_SIZE as u64, PROT_R | PROT_W).unwrap();
        mem.write64(live_va, 0x1234_5678_9abc_def0).unwrap();

        assert!(!mem.is_range_free(min_addr, (PAGE_SIZE * 4) as u64));
        assert!(mem.is_range_free(min_addr, PAGE_SIZE as u64));

        // Request 4 pages starting from min_addr: must skip past live_va and leave live_va intact.
        let mut cursor = min_addr;
        let va = mem
            .alloc_anon_range(&mut cursor, min_addr, max_addr, (PAGE_SIZE * 4) as u64, 0, PROT_R | PROT_W)
            .expect("allocate 4 pages past 1-page hole");
        assert!(va >= live_va + PAGE_SIZE as u64);
        assert_eq!(mem.read64(live_va).unwrap(), 0x1234_5678_9abc_def0);
        mem.unmap(va, (PAGE_SIZE * 4) as u64);

        // Wrap-around test: repeatedly allocate and unmap >2x the entire [min_addr, max_addr) span.
        let span = max_addr - min_addr;
        let chunk = (PAGE_SIZE * 4) as u64;
        let mut total_alloc = 0u64;
        while total_alloc < span * 3 {
            let addr = mem
                .alloc_anon_range(&mut cursor, min_addr, max_addr, chunk, 0, PROT_R | PROT_W)
                .expect("wrap-around allocation should recycle unmapped space");
            assert!(addr >= min_addr && addr + chunk <= max_addr);
            mem.write64(addr, total_alloc).unwrap();
            assert_eq!(mem.read64(live_va).unwrap(), 0x1234_5678_9abc_def0);
            mem.unmap(addr, chunk);
            total_alloc += chunk;
        }
        assert_eq!(mem.resident_pages(), 1);
    }
}
