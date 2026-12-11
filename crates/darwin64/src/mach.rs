//! 64-bit Darwin Mach IPC, MIG, port sets, timers, XPC v5 system services, and cross-process `MachBus64`.

use crate::iokit::IoKit64;
use crate::persona::Iphone8Persona;
use crate::xpc::{decode_xpc_message, encode_xpc_message, XpcValue};
use a64cpu::mem::Memory;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const HOST_PORT: u32 = 0x103;
pub const TASK_PORT: u32 = 0x10b;
pub const BOOTSTRAP_PORT: u32 = 0x113;
pub const SYSTEM_CLOCK_PORT: u32 = 0x117;
pub const IO_MASTER_PORT: u32 = 0x11f;
pub const THREAD_PORT: u32 = 0x203;

pub const MACH_SEND_MSG: u32 = 0x0000_0001;
pub const MACH_RCV_MSG: u32 = 0x0000_0002;
pub const MACH_RCV_LARGE: u32 = 0x0000_0004;
pub const MACH_SEND_TIMEOUT: u32 = 0x0000_0010;
pub const MACH_RCV_TIMEOUT: u32 = 0x0000_0100;
pub const MSGH_BITS_COMPLEX: u32 = 0x8000_0000;

pub const MACH_MSG_SUCCESS: u32 = 0;
pub const MACH_SEND_INVALID_DATA: u32 = 0x1000_0002;
pub const MACH_RCV_TIMED_OUT: u32 = 0x1000_4003;
pub const MACH_RCV_TOO_LARGE: u32 = 0x1000_4004;

pub const NDR: [u8; 8] = [0, 0, 0, 0, 1, 0, 0, 0];

#[derive(Debug, Clone)]
pub struct BusMessage {
    pub raw: Vec<u8>,
    pub ool_blobs: Vec<Vec<u8>>,
    pub reply_bus_port: Option<u32>,
    pub sender_pid: u32,
}

/// Shared cross-process Mach/XPC service registry and mailbox broker.
#[derive(Debug, Default)]
pub struct MachBus64 {
    next_bus_port: u32,
    services: HashMap<String, u32>,
    mailboxes: HashMap<u32, VecDeque<BusMessage>>,
}

impl MachBus64 {
    pub fn new() -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            next_bus_port: 0x1_0000,
            services: HashMap::new(),
            mailboxes: HashMap::new(),
        }))
    }

    pub fn alloc_bus_port(&mut self) -> u32 {
        let p = self.next_bus_port;
        self.next_bus_port += 4;
        self.mailboxes.entry(p).or_default();
        p
    }

    pub fn register_service(&mut self, name: &str) -> u32 {
        if let Some(&p) = self.services.get(name) {
            return p;
        }
        let p = self.alloc_bus_port();
        self.services.insert(name.to_string(), p);
        p
    }

    pub fn lookup_service(&self, name: &str) -> Option<u32> {
        self.services.get(name).copied()
    }

    pub fn send(&mut self, bus_port: u32, msg: BusMessage) {
        self.mailboxes.entry(bus_port).or_default().push_back(msg);
    }

    pub fn recv(&mut self, bus_port: u32) -> Option<BusMessage> {
        self.mailboxes.get_mut(&bus_port).and_then(|q| q.pop_front())
    }

    pub fn has_pending(&self, bus_port: u32) -> bool {
        self.mailboxes.get(&bus_port).is_some_and(|q| !q.is_empty())
    }
}

#[derive(Debug, Clone)]
pub struct QueuedMachMsg {
    pub bytes: Vec<u8>,
    pub ool_blobs: Vec<Vec<u8>>,
    pub dest_port: u32,
    pub sender_pid: u32,
}

#[derive(Debug, Default)]
pub struct ReceivePort {
    pub messages: VecDeque<QueuedMachMsg>,
    pub context: u64,
    pub bus_port: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct MkTimer {
    pub port: u32,
    pub deadline: Option<Instant>,
}

#[derive(Debug)]
pub enum MachMsgOutcome {
    Done(u32),
    NeedWait {
        port_or_set: u32,
        deadline: Option<Instant>,
    },
}

pub struct MachState64 {
    pub pid: u32,
    pub next_port: u32,
    pub ports: HashMap<u32, ReceivePort>,
    pub port_sets: HashMap<u32, BTreeSet<u32>>,
    pub service_ports: HashMap<u32, String>,
    pub service_by_name: HashMap<String, u32>,
    pub bus_send_ports: HashMap<u32, u32>, // local port -> bus_port
    pub bus_recv_ports: HashMap<u32, u32>, // bus_port -> local port
    pub timers: HashMap<u32, MkTimer>,
    pub bus: Option<Arc<Mutex<MachBus64>>>,
    pub data_root: PathBuf,
    pub prefs_cache: HashMap<String, BTreeMap<String, XpcValue>>,
    pub notify_states: HashMap<String, u64>,
    pub iokit: IoKit64,
    pub created_semaphores: Vec<(u32, u32)>,
    pub destroyed_semaphores: Vec<u32>,
}

impl MachState64 {
    pub fn new(pid: u32, data_root: PathBuf, bus: Option<Arc<Mutex<MachBus64>>>) -> Self {
        let mut s = Self {
            pid,
            next_port: 0x303,
            ports: HashMap::new(),
            port_sets: HashMap::new(),
            service_ports: HashMap::new(),
            service_by_name: HashMap::new(),
            bus_send_ports: HashMap::new(),
            bus_recv_ports: HashMap::new(),
            timers: HashMap::new(),
            bus,
            data_root,
            prefs_cache: HashMap::new(),
            notify_states: HashMap::new(),
            iokit: IoKit64::new(),
            created_semaphores: Vec::new(),
            destroyed_semaphores: Vec::new(),
        };
        s.notify_states.insert("com.apple.backboardd.orientation".into(), 1);
        s.notify_states.insert("com.apple.backboardd.unambiguousOrientation".into(), 1);
        s.iokit.init_default_registry(&mut s.next_port);
        s
    }

    pub fn alloc_port(&mut self) -> u32 {
        let p = self.next_port;
        self.next_port += 4;
        self.ports.entry(p).or_default();
        p
    }

    pub fn release_port(&mut self, port: u32) {
        if port < 0x300
            || self.service_ports.contains_key(&port)
            || self.timers.contains_key(&port)
            || self.bus_send_ports.contains_key(&port)
        {
            return;
        }
        self.ports.remove(&port);
        for set in self.port_sets.values_mut() {
            set.remove(&port);
        }
    }

    pub fn set_port_context(&mut self, port: u32, context: u64) {
        self.ports.entry(port).or_default().context = context;
    }

    pub fn get_port_context(&self, port: u32) -> u64 {
        self.ports.get(&port).map(|p| p.context).unwrap_or(0)
    }

    pub fn alloc_port_set(&mut self) -> u32 {
        let p = self.next_port;
        self.next_port += 4;
        self.port_sets.entry(p).or_default();
        p
    }

    pub fn insert_member(&mut self, port: u32, set: u32) {
        self.port_sets.entry(set).or_default().insert(port);
    }

    pub fn extract_member(&mut self, port: u32, set: u32) {
        if let Some(s) = self.port_sets.get_mut(&set) {
            s.remove(&port);
        }
    }

    pub fn move_member(&mut self, port: u32, set: u32) {
        for s in self.port_sets.values_mut() {
            s.remove(&port);
        }
        if set != 0 {
            self.port_sets.entry(set).or_default().insert(port);
        }
    }

    pub fn enqueue_local(&mut self, port: u32, bytes: Vec<u8>) {
        self.enqueue_with_pid(port, bytes, self.pid);
    }

    pub fn enqueue_service_reply(&mut self, port: u32, bytes: Vec<u8>) {
        self.enqueue_with_pid(port, bytes, 1);
    }

    fn enqueue_with_pid(&mut self, port: u32, bytes: Vec<u8>, sender_pid: u32) {
        self.ports
            .entry(port)
            .or_default()
            .messages
            .push_back(QueuedMachMsg {
                bytes,
                ool_blobs: Vec::new(),
                dest_port: port,
                sender_pid,
            });
    }

    /// Registers a named service on the shared `MachBus64`, returning a local receive port.
    pub fn register_bus_service(&mut self, name: &str) -> u32 {
        let local = self.alloc_port();
        if let Some(bus) = &self.bus {
            let bus_port = bus.lock().unwrap().register_service(name);
            self.ports.entry(local).or_default().bus_port = Some(bus_port);
            self.bus_recv_ports.insert(bus_port, local);
            self.bus_send_ports.insert(local, bus_port);
        }
        self.service_ports.insert(local, name.to_string());
        self.service_by_name.insert(name.to_string(), local);
        local
    }

    /// Resolves a service name to a local send port (preferring live `MachBus64` peer services, then HLE services).
    pub fn resolve_service(&mut self, name: &str) -> u32 {
        if let Some(&existing) = self.service_by_name.get(name) {
            return existing;
        }
        let found_bus_port = self
            .bus
            .as_ref()
            .and_then(|bus| bus.lock().unwrap().lookup_service(name));
        if let Some(bus_port) = found_bus_port {
            let local = self.alloc_port();
            self.bus_send_ports.insert(local, bus_port);
            self.service_ports.insert(local, name.to_string());
            self.service_by_name.insert(name.to_string(), local);
            return local;
        }
        let local = self.alloc_port();
        self.service_ports.insert(local, name.to_string());
        self.service_by_name.insert(name.to_string(), local);
        local
    }

    pub fn mk_timer_create(&mut self) -> u32 {
        let port = self.alloc_port();
        self.timers.insert(port, MkTimer { port, deadline: None });
        port
    }

    pub fn mk_timer_destroy(&mut self, port: u32) {
        self.timers.remove(&port);
        self.ports.remove(&port);
    }

    pub fn mk_timer_arm(&mut self, port: u32, expire_ns_from_now: u64) {
        let dl = Instant::now() + Duration::from_nanos(expire_ns_from_now.min(10_000_000_000));
        self.timers.entry(port).or_insert(MkTimer { port, deadline: None }).deadline = Some(dl);
    }

    pub fn mk_timer_cancel(&mut self, port: u32) {
        if let Some(t) = self.timers.get_mut(&port) {
            t.deadline = None;
        }
    }

    /// Expedites any armed `mk_timer` so an idle `CFRunLoop` wakes immediately on user input.
    pub fn expedite_timers(&mut self) {
        let now = Instant::now();
        for t in self.timers.values_mut() {
            if t.deadline.is_some() {
                t.deadline = Some(now);
            }
        }
    }

    /// Fires any expired `mk_timer`s and pulls any incoming `MachBus64` messages into local receive queues.
    pub fn pump_events(&mut self) {
        let now = Instant::now();
        let mut fired = Vec::new();
        for (port, timer) in &mut self.timers {
            if let Some(dl) = timer.deadline {
                if now >= dl {
                    timer.deadline = None;
                    fired.push(*port);
                }
            }
        }
        for port in fired {
            // Standard XNU mk_timer expiration message (msgh_id = 0x41 / 65, 48 bytes)
            // On receive, XNU places the destination timer port in msgh_local_port (+12).
            let mut msg = vec![0u8; 48];
            msg[0..4].copy_from_slice(&0x1200u32.to_le_bytes());
            msg[4..8].copy_from_slice(&48u32.to_le_bytes());
            msg[12..16].copy_from_slice(&port.to_le_bytes());
            msg[20..24].copy_from_slice(&65i32.to_le_bytes());
            self.enqueue_local(port, msg);
        }

        // Pull pending cross-process messages from MachBus64
        if let Some(bus) = self.bus.clone() {
            let mut guard = bus.lock().unwrap();
            let pairs: Vec<(u32, u32)> = self.bus_recv_ports.iter().map(|(&b, &l)| (b, l)).collect();
            for (bus_port, local_port) in pairs {
                while let Some(bm) = guard.recv(bus_port) {
                    let mut raw = bm.raw;
                    // On receive, XNU places destination in msgh_local_port (+12) and reply port in msgh_remote_port (+8).
                    if raw.len() >= 16 {
                        let reply_local = if let Some(reply_bus) = bm.reply_bus_port {
                            let local_reply = self.alloc_port();
                            self.bus_send_ports.insert(local_reply, reply_bus);
                            local_reply
                        } else {
                            0
                        };
                        raw[8..12].copy_from_slice(&reply_local.to_le_bytes());
                        raw[12..16].copy_from_slice(&local_port.to_le_bytes());
                    }
                    self.ports
                        .entry(local_port)
                        .or_default()
                        .messages
                        .push_back(QueuedMachMsg {
                            bytes: raw,
                            ool_blobs: bm.ool_blobs,
                            dest_port: local_port,
                            sender_pid: bm.sender_pid,
                        });
                }
            }
        }
    }

    pub fn next_timer_deadline(&self) -> Option<Instant> {
        self.timers.values().filter_map(|t| t.deadline).min()
    }

    pub fn pop_message_for(&mut self, port_or_set: u32) -> Option<QueuedMachMsg> {
        self.pump_events();
        if let Some(members) = self.port_sets.get(&port_or_set).cloned() {
            for member in members {
                if let Some(msg) = self.ports.get_mut(&member).and_then(|p| p.messages.pop_front()) {
                    return Some(msg);
                }
            }
            return None;
        }
        self.ports
            .get_mut(&port_or_set)
            .and_then(|p| p.messages.pop_front())
    }

    pub fn has_message_for(&mut self, port_or_set: u32) -> bool {
        self.pump_events();
        if let Some(members) = self.port_sets.get(&port_or_set) {
            return members
                .iter()
                .any(|m| self.ports.get(m).is_some_and(|p| !p.messages.is_empty()));
        }
        self.ports
            .get(&port_or_set)
            .is_some_and(|p| !p.messages.is_empty())
    }

    /// Writes a received Mach message into guest memory, materializing OOL blobs & trailer.
    pub fn deliver_to_guest(
        &mut self,
        msg: QueuedMachMsg,
        msg_addr: u64,
        rcv_size: usize,
        option: u32,
        mem: &mut Memory,
        alloc_vm: &mut impl FnMut(&mut Memory, u64) -> Option<u64>,
    ) -> u32 {
        let mut bytes = msg.bytes;
        // Ensure msgh_local_port (+12) identifies the receiving port when arriving via a port set
        if bytes.len() >= 16 && u32::from_le_bytes(bytes[12..16].try_into().unwrap()) == 0 {
            bytes[12..16].copy_from_slice(&msg.dest_port.to_le_bytes());
        }
        // Materialize any OOL descriptors (16-byte arm64 layout) if present
        if !msg.ool_blobs.is_empty() && bytes.len() >= 28 {
            let bits = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            if (bits & MSGH_BITS_COMPLEX) != 0 {
                let dcount = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
                let mut cur = 28usize;
                let mut blob_idx = 0usize;
                for _ in 0..dcount {
                    if cur + 12 > bytes.len() {
                        break;
                    }
                    let dtype = bytes[cur + 11];
                    if dtype == 0 {
                        cur += 12; // port descriptor
                    } else if dtype == 1 && cur + 16 <= bytes.len() {
                        if let Some(blob) = msg.ool_blobs.get(blob_idx) {
                            if let Some(va) = alloc_vm(mem, blob.len().max(1) as u64) {
                                let _ = mem.write_raw(va, blob);
                                bytes[cur..cur + 8].copy_from_slice(&va.to_le_bytes());
                                bytes[cur + 12..cur + 16].copy_from_slice(&(blob.len() as u32).to_le_bytes());
                            }
                            blob_idx += 1;
                        }
                        cur += 16;
                    } else {
                        cur += 16;
                    }
                }
            }
        }

        // Compute requested trailer size from MACH_RCV_TRAILER_ELEMENTS (bits 24..27)
        let trailer_type = (option >> 24) & 0x0f;
        let trailer_len = match trailer_type {
            0 => 8usize,
            1 => 12,
            2 => 20, // sender security token
            3 => 52, // audit token
            4 => 60, // context
            5 => 68, // mac / av
            _ => 76, // labels / extended
        };
        let aligned_body = (bytes.len() + 3) & !3;
        let total = aligned_body + trailer_len;
        if total > rcv_size {
            if (option & MACH_RCV_LARGE) != 0 && rcv_size >= 24 {
                let sz = bytes.len() as u32;
                let _ = mem.write32(msg_addr + 4, sz);
                let _ = mem.write32(msg_addr + 8, msg.dest_port);
            }
            return MACH_RCV_TOO_LARGE;
        }
        bytes.resize(aligned_body, 0);
        let mut trailer = vec![0u8; trailer_len];
        // mach_msg_trailer_t: format=0, size=trailer_len
        trailer[4..8].copy_from_slice(&(trailer_len as u32).to_le_bytes());
        if trailer_len >= 52 {
            // Audit token: [auid, euid, egid, ruid, rgid, pid, asid, pidversion]
            let uid = if msg.sender_pid == 1 { 0 } else { 501 };
            let tok: [u32; 8] = [uid, uid, uid, uid, uid, msg.sender_pid, 1, 1];
            for (i, w) in tok.iter().enumerate() {
                trailer[20 + i * 4..24 + i * 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        if trailer_len >= 60 {
            let ctx = self.get_port_context(msg.dest_port);
            trailer[52..60].copy_from_slice(&ctx.to_le_bytes());
        }
        bytes.extend_from_slice(&trailer);
        if mem.write_bytes(msg_addr, &bytes).is_err() {
            return MACH_SEND_INVALID_DATA;
        }
        MACH_MSG_SUCCESS
    }

    /// Handles `mach_msg_trap` / `mach_msg_overwrite_trap` (send and/or receive).
    #[allow(clippy::too_many_arguments)]
    pub fn handle_mach_msg(
        &mut self,
        msg_addr: u64,
        option: u32,
        send_size: usize,
        rcv_size: usize,
        rcv_name: u32,
        timeout_ms: u32,
        persona: &Iphone8Persona,
        mem: &mut Memory,
        alloc_vm: &mut impl FnMut(&mut Memory, u64) -> Option<u64>,
    ) -> (i32, u32, MachMsgOutcome) {
        let mut trace_id = 0i32;
        let mut trace_remote = 0u32;

        if (option & MACH_SEND_MSG) != 0 && send_size >= 24 {
            let mut req = vec![0u8; send_size.min(1024 * 1024)];
            if mem.read_bytes(msg_addr, &mut req).is_err() {
                return (0, 0, MachMsgOutcome::Done(MACH_SEND_INVALID_DATA));
            }
            let bits = u32::from_le_bytes(req[0..4].try_into().unwrap());
            let remote = u32::from_le_bytes(req[8..12].try_into().unwrap());
            let local = u32::from_le_bytes(req[12..16].try_into().unwrap());
            let msgh_id = i32::from_le_bytes(req[20..24].try_into().unwrap());
            trace_id = msgh_id;
            trace_remote = remote;

            // Extract any 64-bit OOL memory descriptors from sender VM
            let ool_blobs = extract_ool_blobs(&req, bits, mem);

            // 1. Cross-process MachBus64 routing if destination is a bus-backed peer port
            if let Some(&dest_bus_port) = self.bus_send_ports.get(&remote) {
                let reply_bus_port = if local != 0 {
                    if let Some(&existing) = self.ports.get(&local).and_then(|p| p.bus_port.as_ref()) {
                        Some(existing)
                    } else if let Some(bus) = &self.bus {
                        let bp = bus.lock().unwrap().alloc_bus_port();
                        self.ports.entry(local).or_default().bus_port = Some(bp);
                        self.bus_recv_ports.insert(bp, local);
                        Some(bp)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(bus) = &self.bus {
                    bus.lock().unwrap().send(
                        dest_bus_port,
                        BusMessage {
                            raw: req,
                            ool_blobs,
                            reply_bus_port,
                            sender_pid: self.pid,
                        },
                    );
                }
            } else if self.iokit.owns(remote) {
                if let Some(rep) = self.iokit.handle_mig(
                    remote,
                    local,
                    msgh_id,
                    &req,
                    &mut self.next_port,
                    mem,
                    alloc_vm,
                ) {
                    if local != 0 {
                        self.enqueue_service_reply(local, rep);
                    }
                }
            } else if let Some(rep) = self.dispatch_kernel_or_service(
                remote,
                local,
                msgh_id,
                bits,
                rcv_size,
                &req,
                &ool_blobs,
                persona,
                mem,
                alloc_vm,
            ) {
                if local != 0 {
                    self.enqueue_service_reply(local, rep);
                }
            } else if self.ports.contains_key(&remote) {
                // Local intra-process Mach message delivery (thread-to-thread / CFRunLoop / in-process XPC)
                // XNU swaps msgh_remote_port (+8) and msgh_local_port (+12) and converts send-side
                // dispositions (COPY_SEND=19/MAKE_SEND=20 -> PORT_SEND=17, MAKE_SEND_ONCE=21 -> PORT_SEND_ONCE=18).
                let copyout_disp = |d: u32| -> u32 {
                    match d {
                        19 | 20 => 17, // MACH_MSG_TYPE_PORT_SEND
                        21 => 18,      // MACH_MSG_TYPE_PORT_SEND_ONCE
                        other => other,
                    }
                };
                let mut delivered = req;
                let r_bits = copyout_disp(bits & 0x1f);
                let l_bits = copyout_disp((bits >> 8) & 0x1f);
                let swapped_bits = (bits & !0x1f1f) | l_bits | (r_bits << 8);
                delivered[0..4].copy_from_slice(&swapped_bits.to_le_bytes());
                delivered[8..12].copy_from_slice(&local.to_le_bytes());
                delivered[12..16].copy_from_slice(&remote.to_le_bytes());
                if (swapped_bits & MSGH_BITS_COMPLEX) != 0 && delivered.len() >= 28 {
                    let dcount = u32::from_le_bytes(delivered[24..28].try_into().unwrap()) as usize;
                    let mut cur = 28usize;
                    for _ in 0..dcount {
                        if cur + 12 > delivered.len() {
                            break;
                        }
                        let dtype = delivered[cur + 11];
                        if dtype == 0 {
                            delivered[cur + 10] = copyout_disp(delivered[cur + 10] as u32) as u8;
                            cur += 12;
                        } else {
                            cur += 16;
                        }
                    }
                }
                self.ports
                    .entry(remote)
                    .or_default()
                    .messages
                    .push_back(QueuedMachMsg {
                        bytes: delivered,
                        ool_blobs,
                        dest_port: remote,
                        sender_pid: self.pid,
                    });
            } else if local != 0 {
                // Fallback MIG reply for unknown port so guest doesn't deadlock
                let rep = simple_mig_reply(local, msgh_id.wrapping_add(100), 0);
                self.enqueue_local(local, rep);
            }
        }

        if (option & MACH_RCV_MSG) != 0 {
            if let Some(msg) = self.pop_message_for(rcv_name) {
                let kr = self.deliver_to_guest(msg, msg_addr, rcv_size, option, mem, alloc_vm);
                return (trace_id, trace_remote, MachMsgOutcome::Done(kr));
            }
            if (option & MACH_RCV_TIMEOUT) != 0 && timeout_ms == 0 {
                return (trace_id, trace_remote, MachMsgOutcome::Done(MACH_RCV_TIMED_OUT));
            }
            let deadline = if (option & MACH_RCV_TIMEOUT) != 0 {
                Some(Instant::now() + Duration::from_millis(timeout_ms as u64))
            } else {
                None
            };
            return (
                trace_id,
                trace_remote,
                MachMsgOutcome::NeedWait {
                    port_or_set: rcv_name,
                    deadline,
                },
            );
        }

        (trace_id, trace_remote, MachMsgOutcome::Done(MACH_MSG_SUCCESS))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_kernel_or_service(
        &mut self,
        remote: u32,
        local: u32,
        msgh_id: i32,
        bits: u32,
        rcv_size: usize,
        req: &[u8],
        ool_blobs: &[Vec<u8>],
        persona: &Iphone8Persona,
        mem: &mut Memory,
        alloc_vm: &mut impl FnMut(&mut Memory, u64) -> Option<u64>,
    ) -> Option<Vec<u8>> {
        // 1. Kernel ports: HOST_PORT, TASK_PORT, SYSTEM_CLOCK_PORT, BOOTSTRAP_PORT
        match (remote, msgh_id) {
            (HOST_PORT, 200) => {
                // host_info
                let flavor = read_u32_le(req, 32).unwrap_or(1);
                let mut rep = vec![0u8; 40 + 64];
                rep[0..4].copy_from_slice(&0x12u32.to_le_bytes());
                rep[8..12].copy_from_slice(&local.to_le_bytes());
                rep[20..24].copy_from_slice(&300i32.to_le_bytes());
                rep[24..32].copy_from_slice(&NDR);
                if flavor == 1 {
                    let words: [u32; 12] = [
                        persona.ncpu,
                        persona.ncpu,
                        persona.memsize.min(u32::MAX as u64) as u32,
                        persona.cputype,
                        persona.cpusubtype,
                        persona.ncpu,
                        persona.ncpu,
                        persona.memsize as u32,
                        (persona.memsize >> 32) as u32,
                        persona.ncpu,
                        persona.ncpu,
                        persona.ncpu,
                    ];
                    rep[36..40].copy_from_slice(&12u32.to_le_bytes());
                    for (i, w) in words.iter().enumerate() {
                        rep[40 + i * 4..44 + i * 4].copy_from_slice(&w.to_le_bytes());
                    }
                    rep.truncate(40 + 48);
                } else {
                    rep[36..40].copy_from_slice(&0u32.to_le_bytes());
                    rep.truncate(40);
                }
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            (HOST_PORT, 202) => {
                let mut rep = simple_mig_reply(local, 302, 0);
                rep.extend_from_slice(&16384u32.to_le_bytes());
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            (HOST_PORT, 205) => return Some(port_mig_reply(local, 305, IO_MASTER_PORT)),
            (HOST_PORT, 206) => return Some(port_mig_reply(local, 306, SYSTEM_CLOCK_PORT)),
            (HOST_PORT, 219) => {
                // host_statistics64 (HOST_VM_INFO64)
                let count = 38u32;
                let mut rep = vec![0u8; 40 + (count as usize) * 4];
                rep[0..4].copy_from_slice(&0x12u32.to_le_bytes());
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                rep[8..12].copy_from_slice(&local.to_le_bytes());
                rep[20..24].copy_from_slice(&319i32.to_le_bytes());
                rep[24..32].copy_from_slice(&NDR);
                rep[36..40].copy_from_slice(&count.to_le_bytes());
                let vm = &mut rep[40..];
                vm[0..4].copy_from_slice(&65536u32.to_le_bytes());
                vm[4..8].copy_from_slice(&32768u32.to_le_bytes());
                vm[8..12].copy_from_slice(&16384u32.to_le_bytes());
                vm[12..16].copy_from_slice(&16384u32.to_le_bytes());
                return Some(rep);
            }
            (HOST_PORT, 222) => {
                let vp = self.alloc_port();
                return Some(port_mig_reply(local, 322, vp));
            }
            (SYSTEM_CLOCK_PORT, 1000) => {
                let dur = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
                let mut rep = simple_mig_reply(local, 1100, 0);
                rep.extend_from_slice(&(dur.as_secs() as u32).to_le_bytes());
                rep.extend_from_slice(&dur.subsec_nanos().to_le_bytes());
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            (TASK_PORT, 3409) => {
                let which = read_u32_le(req, 32).unwrap_or(4);
                let port = match which {
                    1 => HOST_PORT,
                    4 => BOOTSTRAP_PORT,
                    _ => 0,
                };
                return Some(port_mig_reply(local, 3509, port));
            }
            (_, 11601) => {
                // firehose_send_push_and_wait (libdispatch/os_log -> logd):
                // Return KERN_FAILURE (5) so libdispatch drops the full ring chunk instead of retrying forever.
                if local == 0 {
                    return None;
                }
                return Some(simple_mig_reply(local, 11701, 5));
            }
            (_, 11602) => {
                // firehose_send_push_async (one-way logd flush)
                return None;
            }
            (TASK_PORT, 3418) => {
                // semaphore_create(task, &semaphore, policy, value)
                let init_val = read_u32_le(req, 36).unwrap_or(0);
                let sport = self.alloc_port();
                self.created_semaphores.push((sport, init_val));
                return Some(port_mig_reply(local, 3518, sport));
            }
            (TASK_PORT, 3419) => {
                // semaphore_destroy(task, semaphore)
                let is_complex = (read_u32_le(req, 0).unwrap_or(0) & 0x8000_0000) != 0;
                let sport = read_u32_le(req, if is_complex { 28 } else { 32 }).unwrap_or(0);
                if sport != 0 {
                    self.release_port(sport);
                    self.destroyed_semaphores.push(sport);
                }
                return Some(simple_mig_reply(local, 3519, 0));
            }
            (TASK_PORT, 3201) => {
                // mach_port_type(task, name, &ptype) -> non-complex 40-byte (0x28) reply
                let port = read_u32_le(req, 32).unwrap_or(0);
                if port == 0 || port == u32::MAX {
                    return Some(simple_mig_reply(local, 3301, 15)); // KERN_INVALID_NAME
                }
                let ptype: u32 = if self.port_sets.contains_key(&port) {
                    0x0008_0000 // MACH_PORT_TYPE_PORT_SET
                } else {
                    0x0003_0000 // MACH_PORT_TYPE_SEND | MACH_PORT_TYPE_RECEIVE
                };
                let mut rep = simple_mig_reply(local, 3301, 0);
                rep.extend_from_slice(&ptype.to_le_bytes());
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            (TASK_PORT, 3204) => {
                // mach_port_allocate(task, right)
                let right = read_u32_le(req, 32).unwrap_or(1);
                let p = if right == 2 {
                    self.alloc_port_set()
                } else {
                    self.alloc_port()
                };
                let mut rep = simple_mig_reply(local, 3304, 0);
                rep.extend_from_slice(&p.to_le_bytes());
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            (TASK_PORT, 3207) => {
                // mach_port_get_refs(task, name, right, &refs) -> non-complex 40-byte (0x28) reply
                let port = read_u32_le(req, 32).unwrap_or(0);
                let right = read_u32_le(req, 36).unwrap_or(0);
                if port == 0 || port == u32::MAX {
                    return Some(simple_mig_reply(local, 3307, 15));
                }
                let refs: u32 = if right == 4 {
                    0 // MACH_PORT_RIGHT_DEAD_NAME
                } else if right == 3 {
                    u32::from(self.port_sets.contains_key(&port))
                } else {
                    1
                };
                let mut rep = simple_mig_reply(local, 3307, 0);
                rep.extend_from_slice(&refs.to_le_bytes());
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            (TASK_PORT, 3208) => {
                // mach_port_move_member(task, member, after)
                if let (Some(member), Some(set)) = (read_u32_le(req, 32), read_u32_le(req, 36)) {
                    self.move_member(member, set);
                }
                return Some(simple_mig_reply(local, 3308, 0));
            }
            (TASK_PORT, 3213) => {
                // mach_port_request_notification -> complex reply with previous = 0 (MACH_MSG_TYPE_PORT_SEND_ONCE = 18)
                let mut rep = port_mig_reply(local, 3313, 0);
                rep[38] = 18;
                return Some(rep);
            }
            (TASK_PORT, 3217) => {
                // mach_port_get_attributes(task, name, flavor, info_out, &count)
                let flavor = read_u32_le(req, 36).unwrap_or(1);
                let count = read_u32_le(req, 40).unwrap_or(1).clamp(1, 16);
                let mut rep = simple_mig_reply(local, 3317, 0);
                rep.extend_from_slice(&count.to_le_bytes());
                let mut words = vec![0u32; count as usize];
                if flavor == 1 && !words.is_empty() {
                    words[0] = 5; // MACH_PORT_QLIMIT_DEFAULT
                }
                for w in words {
                    rep.extend_from_slice(&w.to_le_bytes());
                }
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            (TASK_PORT, 3228) => {
                // mach_port_get_context(task, name)
                let port = read_u32_le(req, 32).unwrap_or(0);
                let ctx = self.get_port_context(port);
                let mut rep = simple_mig_reply(local, 3328, 0);
                rep.extend_from_slice(&ctx.to_le_bytes());
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            (TASK_PORT, 3229) => {
                // mach_port_set_context(task, name, context)
                if let Some(port) = read_u32_le(req, 32) {
                    let ctx = read_u64_le(req, 36).unwrap_or(0);
                    self.set_port_context(port, ctx);
                }
                return Some(simple_mig_reply(local, 3329, 0));
            }
            (TASK_PORT, 3231) => {
                // mach_port_construct(task, options, context, &name)
                let ctx = if req.len() >= 64 {
                    read_u64_le(req, req.len() - 8).unwrap_or(0)
                } else {
                    0
                };
                let p = self.alloc_port();
                self.set_port_context(p, ctx);
                let mut rep = simple_mig_reply(local, 3331, 0);
                rep.extend_from_slice(&p.to_le_bytes());
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            (TASK_PORT, 3402) => {
                // task_threads(target_task, &act_list, &act_listCnt)
                // Complex MIG reply (56 bytes on arm64):
                // 24B hdr + 4B dcount(1) + 16B mach_msg_ool_ports_descriptor_t + 8B NDR + 4B count
                let count = 1u32;
                let Some(va) = alloc_vm(mem, 4096) else {
                    return Some(simple_mig_reply(local, 3502, 3));
                };
                let _ = mem.write32(va, THREAD_PORT);
                let mut rep = Vec::with_capacity(56);
                rep.extend_from_slice(&(MSGH_BITS_COMPLEX | 0x12).to_le_bytes());
                rep.extend_from_slice(&56u32.to_le_bytes());
                rep.extend_from_slice(&local.to_le_bytes());
                rep.extend_from_slice(&0u32.to_le_bytes());
                rep.extend_from_slice(&0u32.to_le_bytes());
                rep.extend_from_slice(&3502i32.to_le_bytes());
                rep.extend_from_slice(&1u32.to_le_bytes()); // msgh_descriptor_count
                // mach_msg_ool_ports_descriptor_t (16 bytes on arm64)
                rep.extend_from_slice(&va.to_le_bytes());
                rep.push(0);  // deallocate
                rep.push(0);  // copy
                rep.push(17); // MACH_MSG_TYPE_PORT_SEND
                rep.push(2);  // MACH_MSG_OOL_PORTS_DESCRIPTOR
                rep.extend_from_slice(&count.to_le_bytes());
                rep.extend_from_slice(&NDR);
                rep.extend_from_slice(&count.to_le_bytes());
                return Some(rep);
            }
            (TASK_PORT, 3405) => {
                // task_info(task, flavor, out_count)
                let flavor = read_u32_le(req, 32).unwrap_or(0);
                let req_count = read_u32_le(req, 36).unwrap_or(8).min(64);
                let mut rep = simple_mig_reply(local, 3505, 0);
                if flavor == 15 {
                    // TASK_AUDIT_TOKEN (8 u32 words)
                    let cnt = req_count.min(8);
                    rep.extend_from_slice(&cnt.to_le_bytes());
                    let tok: [u32; 8] = [501, 501, 501, 501, 501, self.pid, 1, 1];
                    for &w in &tok[..cnt as usize] {
                        rep.extend_from_slice(&w.to_le_bytes());
                    }
                } else {
                    rep.extend_from_slice(&req_count.to_le_bytes());
                    rep.resize(rep.len() + (req_count as usize) * 4, 0);
                }
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            (TASK_PORT, 4800) => {
                // mach_vm_allocate(task, addr, size, flags)
                let size = read_u64_le(req, 40).unwrap_or(16384);
                if let Some(va) = alloc_vm(mem, size) {
                    let mut rep = simple_mig_reply(local, 4900, 0);
                    rep.extend_from_slice(&va.to_le_bytes());
                    let sz = rep.len() as u32;
                    rep[4..8].copy_from_slice(&sz.to_le_bytes());
                    return Some(rep);
                }
                return Some(simple_mig_reply(local, 4900, 3));
            }
            (TASK_PORT, 4802) | (TASK_PORT, 3802) => {
                // mach_vm_deallocate / vm_deallocate(target, address, size)
                if let (Some(addr), Some(size)) = (read_u64_le(req, 32), read_u64_le(req, 40)) {
                    mem.unmap(addr, size);
                }
                return Some(simple_mig_reply(local, msgh_id + 100, 0));
            }
            (TASK_PORT, 4811) => {
                // mach_vm_map(task, &addr, size, mask, flags, object, offset, copy, cur_prot, max_prot, inherit)
                // Complex message: 24B hdr + 4B body_count + 12B port_desc + 8B NDR + 8B addr + 8B size
                let size = read_u64_le(req, 56).unwrap_or(16384).clamp(16384, 64 * 1024 * 1024);
                if let Some(va) = alloc_vm(mem, size) {
                    let mut rep = simple_mig_reply(local, 4911, 0);
                    rep.extend_from_slice(&va.to_le_bytes());
                    let sz = rep.len() as u32;
                    rep[4..8].copy_from_slice(&sz.to_le_bytes());
                    return Some(rep);
                }
                return Some(simple_mig_reply(local, 4911, 3));
            }
            (TASK_PORT, 4813) => {
                // mach_vm_remap
                let size = read_u64_le(req, 56).unwrap_or(16384).clamp(16384, 64 * 1024 * 1024);
                if let Some(va) = alloc_vm(mem, size) {
                    let mut rep = simple_mig_reply(local, 4913, 0);
                    rep.extend_from_slice(&va.to_le_bytes());
                    rep.extend_from_slice(&3u32.to_le_bytes()); // cur_prot
                    rep.extend_from_slice(&3u32.to_le_bytes()); // max_prot
                    let sz = rep.len() as u32;
                    rep[4..8].copy_from_slice(&sz.to_le_bytes());
                    return Some(rep);
                }
                return Some(simple_mig_reply(local, 4913, 3));
            }
            (TASK_PORT, 4817) => {
                // mach_make_memory_entry_64(target, &size, offset, perm, &object_handle, parent_entry)
                // Request: complex (1 port desc) -> 24B hdr + 4B cnt + 12B desc + 8B NDR + 8B size
                // Reply (4917): complex (1 port desc) -> 24B hdr + 4B cnt + 12B desc + 8B NDR + 8B size = 56B
                let size = read_u64_le(req, 48).unwrap_or(16384);
                let mem_port = self.alloc_port();
                let mut rep = port_mig_reply(local, 4917, mem_port);
                rep.extend_from_slice(&NDR);
                rep.extend_from_slice(&size.to_le_bytes());
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            (TASK_PORT, _) | (HOST_PORT, _) => {
                return Some(simple_mig_reply(local, msgh_id.wrapping_add(100), 0));
            }
            (BOOTSTRAP_PORT, _) => {
                return self.handle_bootstrap_request(local, msgh_id, bits, req, ool_blobs);
            }
            _ => {}
        }

        // 2. Named HLE system services
        if let Some(svc_name) = self.service_ports.get(&remote).cloned() {
            return self.handle_hle_service(&svc_name, local, msgh_id, bits, rcv_size, req, ool_blobs, persona);
        }

        None
    }

    fn handle_bootstrap_request(
        &mut self,
        local: u32,
        msgh_id: i32,
        bits: u32,
        req: &[u8],
        ool_blobs: &[Vec<u8>],
    ) -> Option<Vec<u8>> {
        // Classic MIG bootstrap_look_up (404) / bootstrap_look_up2 (408) / bootstrap_check_in (402)
        if matches!(msgh_id, 402 | 404 | 408) && req.len() >= 36 {
            let name_bytes = &req[32..];
            let nul = name_bytes.iter().position(|&b| b == 0).unwrap_or(name_bytes.len());
            let svc = String::from_utf8_lossy(&name_bytes[..nul]).into_owned();
            let port = if msgh_id == 402 {
                self.register_bus_service(&svc)
            } else {
                self.resolve_service(&svc)
            };
            return Some(port_mig_reply(local, msgh_id + 100, port));
        }

        // iOS 11 libxpc xpc_pipe_routine on BOOTSTRAP_PORT
        let xpc_payload = extract_xpc_payload(req, bits, ool_blobs);
        if let Some((ver, XpcValue::Dictionary(dict))) = xpc_payload.and_then(decode_xpc_message) {
            let routine = dict.get("routine").and_then(XpcValue::as_u64).unwrap_or(0);
            let name = dict.get("name").and_then(XpcValue::as_str).unwrap_or("");
            let req_pid = self.pid as u64;
            match routine {
                207 | 804 => {
                    // look_up (207) / look_up2 (804)
                    let port = self.resolve_service(name);
                    let rep_dict = XpcValue::dict([
                        ("error", XpcValue::Int64(0)),
                        ("port", XpcValue::MachSend),
                        ("req_pid", XpcValue::UInt64(req_pid)),
                        ("rec_execcnt", XpcValue::UInt64(1)),
                    ]);
                    return Some(build_xpc_mach_reply(local, msgh_id, ver, &rep_dict, &[port]));
                }
                206 => {
                    // bootstrap_check_in2 (0xce): dynamic names not pre-registered in launchd
                    // return BOOTSTRAP_UNKNOWN_SERVICE (1102) so CFMessagePortCreateLocal
                    // creates a local CFMachPort and registers it via routine 204 (bootstrap_register2).
                    let rep_dict = XpcValue::dict([
                        ("error", XpcValue::Int64(1102)),
                        ("req_pid", XpcValue::UInt64(req_pid)),
                        ("rec_execcnt", XpcValue::UInt64(1)),
                    ]);
                    return Some(build_xpc_mach_reply(local, msgh_id, ver, &rep_dict, &[]));
                }
                204 => {
                    // bootstrap_register2 (0xcc): bind caller-supplied Mach send right (descriptor #0) to `name`.
                    // Do not insert local guest receive ports into `service_ports` so intra-process
                    // messages deliver to `self.ports` instead of being intercepted as HLE services.
                    let reg_port = if (bits & MSGH_BITS_COMPLEX) != 0 && req.len() >= 32 {
                        read_u32_le(req, 28).unwrap_or(0)
                    } else {
                        0
                    };
                    if !name.is_empty() {
                        if reg_port != 0 {
                            self.service_by_name.insert(name.to_string(), reg_port);
                        } else {
                            let _ = self.register_bus_service(name);
                        }
                    }
                    let rep_dict = XpcValue::dict([
                        ("error", XpcValue::Int64(0)),
                        ("req_pid", XpcValue::UInt64(req_pid)),
                        ("rec_execcnt", XpcValue::UInt64(1)),
                    ]);
                    return Some(build_xpc_mach_reply(local, msgh_id, ver, &rep_dict, &[]));
                }
                805 | 806 => {
                    // check_in / register
                    let port = self.register_bus_service(name);
                    let rep_dict = XpcValue::dict([
                        ("error", XpcValue::Int64(0)),
                        ("port", XpcValue::MachSend),
                        ("req_pid", XpcValue::UInt64(req_pid)),
                        ("rec_execcnt", XpcValue::UInt64(1)),
                    ]);
                    return Some(build_xpc_mach_reply(local, msgh_id, ver, &rep_dict, &[port]));
                }
                _ => {
                    let rep_dict = XpcValue::dict([
                        ("error", XpcValue::Int64(0)),
                        ("req_pid", XpcValue::UInt64(req_pid)),
                        ("rec_execcnt", XpcValue::UInt64(1)),
                    ]);
                    return Some(build_xpc_mach_reply(local, msgh_id, ver, &rep_dict, &[]));
                }
            }
        }

        if local != 0 {
            Some(simple_mig_reply(local, msgh_id.wrapping_add(100), 0))
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_hle_service(
        &mut self,
        svc_name: &str,
        local: u32,
        msgh_id: i32,
        bits: u32,
        rcv_size: usize,
        req: &[u8],
        ool_blobs: &[Vec<u8>],
        persona: &Iphone8Persona,
    ) -> Option<Vec<u8>> {
        // XPC connection w00t handshake (0x77303074) sent to an HLE Mach service:
        // Adopt descriptor #0 (server-side receive port at offset 28) so subsequent XPC messages on that
        // connection route directly to this HLE service handler.
        if msgh_id == 0x7730_3074 {
            let d0 = read_u32_le(req, 28).unwrap_or(0);
            let d1 = read_u32_le(req, 40).unwrap_or(0);
            if std::env::var_os("IP8_TRACE_XPC").is_some() {
                eprintln!("[xpc] w00t svc={svc_name} d0(c2s)={d0} d1(s2c)={d1} local={local}");
            }
            if d0 != 0 {
                self.service_ports.insert(d0, svc_name.to_string());
            }
            return None;
        }

        // BackBoardServices display geometry (iPhone 8: 750x1334 native px @ 2.0x = 375x667 pt)
        if svc_name.contains("backboard.display") {
            if local == 0 {
                return None;
            }
            if msgh_id == 6_001_000 {
                let mut rep = simple_mig_reply(local, 6_001_100, 0);
                rep.extend_from_slice(&1u32.to_le_bytes());
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            if matches!(msgh_id, 6_001_003 | 6_001_004) {
                let mut rep = simple_mig_reply(local, msgh_id + 100, 0);
                for scalar in [750.0f32, 1334.0f32, 2.0f32, 0.0f32] {
                    rep.extend_from_slice(&scalar.to_le_bytes());
                }
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
        }

        // CoreAnimation render server (com.apple.CARenderServer)
        if svc_name.contains("CARenderServer") {
            if local == 0 {
                return None;
            }
            if matches!(msgh_id, 40202 | 40203) {
                // _XRegisterClient / _XRegisterClientOptions -> 56-byte complex reply:
                // 40B port_mig_reply + 8B NDR + u32 client_id + u32 seed
                let client_port = self.alloc_port();
                self.service_ports.insert(client_port, "com.apple.CARenderServer".into());
                let mut rep = port_mig_reply(local, msgh_id + 100, client_port);
                rep.extend_from_slice(&NDR);
                rep.extend_from_slice(&1u32.to_le_bytes()); // client_id
                rep.extend_from_slice(&1u32.to_le_bytes()); // seed
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
                return Some(rep);
            }
            if rcv_size == 48 {
                let port = self.alloc_port();
                self.service_ports.insert(port, "com.apple.CARenderServer".into());
                return Some(port_mig_reply(local, msgh_id.wrapping_add(100), port));
            }
            let target_len = if rcv_size >= 44 && rcv_size <= 512 {
                (rcv_size - 8) & !3
            } else {
                36
            };
            let mut rep = simple_mig_reply(local, msgh_id.wrapping_add(100), 0);
            rep.resize(target_len.max(36), 0);
            if rep.len() >= 40 {
                rep[36..40].copy_from_slice(&1u32.to_le_bytes());
            }
            let sz = rep.len() as u32;
            rep[4..8].copy_from_slice(&sz.to_le_bytes());
            return Some(rep);
        }

        // notifyd (com.apple.system.notification_center)
        if svc_name.contains("notification_center") {
            if local == 0 {
                return None;
            }
            let target_len = if rcv_size >= 44 && rcv_size <= 256 {
                (rcv_size - 8) & !3
            } else {
                36
            };
            let mut rep = simple_mig_reply(local, msgh_id.wrapping_add(100), 0);
            rep.resize(target_len.max(36), 0);
            // notify_get_state (0x4b49d91 / 78945681): return orientation=1 state where queried
            if msgh_id == 78_945_681 && rep.len() >= 44 {
                rep[36..44].copy_from_slice(&1u64.to_le_bytes());
            } else if rep.len() >= 40 {
                // register/check calls return status=0 and non-zero token
                rep[36..40].copy_from_slice(&1u32.to_le_bytes());
            }
            let sz = rep.len() as u32;
            rep[4..8].copy_from_slice(&sz.to_le_bytes());
            return Some(rep);
        }

        let xpc_payload = extract_xpc_payload(req, bits, ool_blobs);
        if let Some((ver, XpcValue::Dictionary(dict))) = xpc_payload.and_then(decode_xpc_message) {
            if std::env::var_os("IP8_TRACE_XPC").is_some() {
                let keys: Vec<&String> = dict.keys().collect();
                eprintln!(
                    "[xpc] req svc={svc_name} msgh_id=0x{:x} local={local} rcv_size={rcv_size} keys={keys:?}",
                    msgh_id as u32
                );
            }
            if svc_name.contains("cfprefsd") {
                return Some(self.handle_cfprefsd(local, msgh_id, ver, &dict));
            }
            if svc_name.contains("mobilegestalt") {
                let rep = XpcValue::dict([
                    ("ProductType", XpcValue::String(persona.machine.clone())),
                    ("HWModelStr", XpcValue::String(persona.model.clone())),
                    ("ProductVersion", XpcValue::String(persona.product_version.clone())),
                    ("BuildVersion", XpcValue::String(persona.product_build.clone())),
                    ("DeviceClass", XpcValue::String("iPhone".into())),
                    ("main-screen-width", XpcValue::Int64(750)),
                    ("main-screen-height", XpcValue::Int64(1334)),
                    ("main-screen-scale", XpcValue::Double(2.0)),
                    ("main-screen-pitch", XpcValue::Int64(326)),
                ]);
                return Some(build_xpc_mach_reply(local, msgh_id, ver, &rep, &[]));
            }
            if svc_name.contains("assertiond") || svc_name.contains("frontboard") || svc_name.contains("tccd") {
                let rep = XpcValue::dict([
                    ("result", XpcValue::Bool(true)),
                    ("allowed", XpcValue::Bool(true)),
                    ("error", XpcValue::Int64(0)),
                ]);
                return Some(build_xpc_mach_reply(local, msgh_id, ver, &rep, &[]));
            }
            let rep = XpcValue::dict([("error", XpcValue::Int64(0))]);
            return Some(build_xpc_mach_reply(local, msgh_id, ver, &rep, &[]));
        }

        if local != 0 {
            let mut rep = simple_mig_reply(local, msgh_id.wrapping_add(100), 0);
            if rcv_size >= 44 && rcv_size <= 512 {
                let target_len = (rcv_size - 8) & !3;
                rep.resize(target_len.max(36), 0);
                let sz = rep.len() as u32;
                rep[4..8].copy_from_slice(&sz.to_le_bytes());
            }
            Some(rep)
        } else {
            None
        }
    }

    fn handle_cfprefsd(
        &mut self,
        local: u32,
        msgh_id: i32,
        ver: u32,
        req: &BTreeMap<String, XpcValue>,
    ) -> Vec<u8> {
        // Multi-message batch (CFPreferencesOperation == 5 with CFPreferencesMessages array)
        if let Some(XpcValue::Array(msgs)) = req.get("CFPreferencesMessages") {
            let mut replies = Vec::with_capacity(msgs.len());
            for m in msgs {
                if let XpcValue::Dictionary(sub) = m {
                    replies.push(self.handle_cfprefsd_dict(sub));
                } else {
                    replies.push(XpcValue::Dictionary(BTreeMap::new()));
                }
            }
            let rep = XpcValue::dict([("CFPreferencesMessages", XpcValue::Array(replies))]);
            return build_xpc_mach_reply(local, msgh_id, ver, &rep, &[]);
        }
        let rep = self.handle_cfprefsd_dict(req);
        build_xpc_mach_reply(local, msgh_id, ver, &rep, &[])
    }

    fn handle_cfprefsd_dict(&mut self, req: &BTreeMap<String, XpcValue>) -> XpcValue {
        let domain = req
            .get("CFPreferencesDomain")
            .and_then(XpcValue::as_str)
            .unwrap_or("kCFPreferencesCurrentApplication")
            .to_string();
        let op = req.get("CFPreferencesOperation").and_then(XpcValue::as_i64).unwrap_or(1);

        // Load domain from disk on first access
        let prefs_dir = self.data_root.join("var/mobile/Library/Preferences");
        let safe_domain = domain.replace('/', "_");
        let plist_path = prefs_dir.join(format!("{safe_domain}.plist"));
        let entry = self.prefs_cache.entry(domain.clone()).or_insert_with(|| {
            let mut map = BTreeMap::new();
            if let Ok(val) = plist::Value::from_file(&plist_path) {
                if let Some(d) = val.into_dictionary() {
                    for (k, v) in d {
                        if let Some(xv) = plist_to_xpc(&v) {
                            map.insert(k, xv);
                        }
                    }
                }
            }
            map
        });

        let key_opt = req
            .get("CFPreferencesKey")
            .or_else(|| req.get("Key"))
            .and_then(XpcValue::as_str);
        let val_opt = req.get("CFPreferencesValue").or_else(|| req.get("Value"));
        if let Some(key) = key_opt {
            if let Some(val) = val_opt {
                if matches!(val, XpcValue::Null) {
                    entry.remove(key);
                } else {
                    entry.insert(key.to_string(), val.clone());
                }
                let _ = fs::create_dir_all(&prefs_dir);
                let mut pd = plist::Dictionary::new();
                for (k, v) in entry.iter() {
                    if let Some(pv) = xpc_to_plist(v) {
                        pd.insert(k.clone(), pv);
                    }
                }
                let _ = plist::Value::Dictionary(pd).to_file_xml(&plist_path);
                return XpcValue::dict([("CFPreferencesErrorType", XpcValue::Int64(0))]);
            }
            if op == 2 {
                let mut map = BTreeMap::new();
                if let Some(v) = entry.get(key) {
                    map.insert("CFPreferencesValue".into(), v.clone());
                }
                return XpcValue::Dictionary(map);
            }
        }

        let mut dict_val = BTreeMap::new();
        for (k, v) in entry.iter() {
            dict_val.insert(k.clone(), v.clone());
        }
        XpcValue::dict([("CFPreferencesPropertyList", XpcValue::Dictionary(dict_val))])
    }
}

fn plist_to_xpc(v: &plist::Value) -> Option<XpcValue> {
    match v {
        plist::Value::String(s) => Some(XpcValue::String(s.clone())),
        plist::Value::Integer(i) => i.as_signed().map(XpcValue::Int64),
        plist::Value::Real(r) => Some(XpcValue::Double(*r)),
        plist::Value::Boolean(b) => Some(XpcValue::Bool(*b)),
        plist::Value::Data(d) => Some(XpcValue::Data(d.clone())),
        _ => None,
    }
}

fn xpc_to_plist(v: &XpcValue) -> Option<plist::Value> {
    match v {
        XpcValue::String(s) => Some(plist::Value::String(s.clone())),
        XpcValue::Int64(i) => Some(plist::Value::Integer((*i).into())),
        XpcValue::UInt64(u) => Some(plist::Value::Integer((*u).into())),
        XpcValue::Double(d) => Some(plist::Value::Real(*d)),
        XpcValue::Bool(b) => Some(plist::Value::Boolean(*b)),
        XpcValue::Data(d) => Some(plist::Value::Data(d.clone())),
        _ => None,
    }
}

fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

fn read_u64_le(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}

fn extract_ool_blobs(req: &[u8], bits: u32, mem: &mut Memory) -> Vec<Vec<u8>> {
    let mut blobs = Vec::new();
    if (bits & MSGH_BITS_COMPLEX) == 0 || req.len() < 28 {
        return blobs;
    }
    let dcount = read_u32_le(req, 24).unwrap_or(0) as usize;
    let mut cur = 28usize;
    for _ in 0..dcount {
        if cur + 12 > req.len() {
            break;
        }
        let dtype = req[cur + 11];
        if dtype == 0 {
            cur += 12;
        } else if dtype == 1 && cur + 16 <= req.len() {
            let addr = read_u64_le(req, cur).unwrap_or(0);
            let size = (read_u32_le(req, cur + 12).unwrap_or(0) as usize).min(4 * 1024 * 1024);
            let mut buf = vec![0u8; size];
            if size > 0 && mem.read_bytes(addr, &mut buf).is_ok() {
                blobs.push(buf);
            } else {
                blobs.push(Vec::new());
            }
            cur += 16;
        } else {
            cur += 16;
        }
    }
    blobs
}

fn extract_xpc_payload<'a>(req: &'a [u8], bits: u32, ool_blobs: &'a [Vec<u8>]) -> Option<&'a [u8]> {
    let mut body_off = 24usize;
    if (bits & MSGH_BITS_COMPLEX) != 0 && req.len() >= 28 {
        let dcount = read_u32_le(req, 24).unwrap_or(0) as usize;
        body_off = 28;
        for _ in 0..dcount {
            if body_off + 12 > req.len() {
                break;
            }
            let dtype = req[body_off + 11];
            body_off += if dtype == 0 { 12 } else { 16 };
        }
    }
    if let Some(inline) = req.get(body_off..) {
        if inline.len() >= 12 && read_u32_le(inline, 0) == Some(crate::xpc::XPC_MAGIC) {
            return Some(inline);
        }
    }
    for blob in ool_blobs {
        if blob.len() >= 12 && read_u32_le(blob, 0) == Some(crate::xpc::XPC_MAGIC) {
            return Some(blob.as_slice());
        }
    }
    None
}

pub fn build_xpc_mach_reply(
    local_port: u32,
    req_msgh_id: i32,
    version: u32,
    dict: &XpcValue,
    ports: &[u32],
) -> Vec<u8> {
    let payload = encode_xpc_message(version, dict);
    let reply_id = if (req_msgh_id as u32 & 0xf000_0000) == 0x1000_0000 {
        (req_msgh_id as u32 & 0x0fff_ffff) | 0x2000_0000
    } else {
        0x2000_0000 | (req_msgh_id as u32 & 0x0fff_ffff)
    };
    let mut rep = Vec::with_capacity(28 + ports.len() * 12 + payload.len());
    let bits = if ports.is_empty() { 0x1200u32 } else { MSGH_BITS_COMPLEX | 0x1200u32 };
    rep.extend_from_slice(&bits.to_le_bytes());
    rep.extend_from_slice(&0u32.to_le_bytes()); // patched below
    rep.extend_from_slice(&0u32.to_le_bytes()); // msgh_remote_port
    rep.extend_from_slice(&local_port.to_le_bytes()); // msgh_local_port
    rep.extend_from_slice(&0u32.to_le_bytes());
    rep.extend_from_slice(&reply_id.to_le_bytes());
    if !ports.is_empty() {
        rep.extend_from_slice(&(ports.len() as u32).to_le_bytes());
        for &p in ports {
            let mut desc = [0u8; 12];
            desc[0..4].copy_from_slice(&p.to_le_bytes());
            desc[10] = 17; // MACH_MSG_TYPE_PORT_SEND
            desc[11] = 0;  // MACH_MSG_PORT_DESCRIPTOR
            rep.extend_from_slice(&desc);
        }
    }
    rep.extend_from_slice(&payload);
    let sz = rep.len() as u32;
    rep[4..8].copy_from_slice(&sz.to_le_bytes());
    rep
}

pub fn simple_mig_reply(local_port: u32, reply_id: i32, ret_code: u32) -> Vec<u8> {
    let mut rep = vec![0u8; 36];
    rep[0..4].copy_from_slice(&0x1200u32.to_le_bytes());
    rep[4..8].copy_from_slice(&36u32.to_le_bytes());
    rep[12..16].copy_from_slice(&local_port.to_le_bytes());
    rep[20..24].copy_from_slice(&reply_id.to_le_bytes());
    rep[24..32].copy_from_slice(&NDR);
    rep[32..36].copy_from_slice(&ret_code.to_le_bytes());
    rep
}

pub fn port_mig_reply(local_port: u32, reply_id: i32, port: u32) -> Vec<u8> {
    let mut rep = vec![0u8; 40];
    rep[0..4].copy_from_slice(&(MSGH_BITS_COMPLEX | 0x1200).to_le_bytes());
    rep[4..8].copy_from_slice(&40u32.to_le_bytes());
    rep[12..16].copy_from_slice(&local_port.to_le_bytes());
    rep[20..24].copy_from_slice(&reply_id.to_le_bytes());
    rep[24..28].copy_from_slice(&1u32.to_le_bytes());
    rep[28..32].copy_from_slice(&port.to_le_bytes());
    rep[38] = 17; // MACH_MSG_TYPE_PORT_SEND
    rep[39] = 0;  // MACH_MSG_PORT_DESCRIPTOR
    rep
}
