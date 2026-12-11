//! 64-bit IOKit registry, `IOMobileFramebuffer` (750x1334 iPhone 8 Retina), `IOSurfaceRoot`, and `IOPlatformExpertDevice`.

use crate::mach::{port_mig_reply, simple_mig_reply, IO_MASTER_PORT};
use a64cpu::mem::Memory;
use std::collections::HashMap;

pub const IPHONE8_FB_WIDTH: u32 = 750;
pub const IPHONE8_FB_HEIGHT: u32 = 1334;
pub const BGRA_FOURCC: u32 = u32::from_be_bytes(*b"BGRA");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IoDevice {
    Root,
    PlatformExpert,
    Display,
    SurfaceRoot,
    KeyStore,
    Power,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoConnection {
    Display,
    SurfaceRoot,
    KeyStore,
    Power,
}

#[derive(Debug, Clone)]
pub struct IoSurface64 {
    pub id: u32,
    pub address: u64,
    pub shared_info: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub bytes_per_element: u32,
    pub pixel_format: u32,
    pub alloc_size: u32,
    pub seed: u32,
}

#[derive(Debug, Default)]
pub struct IoKit64 {
    pub registry: HashMap<IoDevice, u32>,
    pub device_by_port: HashMap<u32, IoDevice>,
    pub connections: HashMap<u32, IoConnection>,
    pub iterators: HashMap<u32, Vec<u32>>,
    pub surfaces: HashMap<u32, IoSurface64>,
    pub next_surface_id: u32,
    pub default_fb_surface: Option<u32>,
    pub swap_id: u32,
}

impl IoKit64 {
    pub fn new() -> Self {
        Self {
            next_surface_id: 1,
            ..Self::default()
        }
    }

    pub fn init_default_registry(&mut self, next_port: &mut u32) {
        let mut alloc = || {
            let p = *next_port;
            *next_port += 4;
            p
        };
        for dev in [
            IoDevice::Root,
            IoDevice::PlatformExpert,
            IoDevice::Display,
            IoDevice::SurfaceRoot,
            IoDevice::KeyStore,
            IoDevice::Power,
        ] {
            let p = alloc();
            self.registry.insert(dev, p);
            self.device_by_port.insert(p, dev);
        }
    }

    pub fn owns(&self, port: u32) -> bool {
        port == IO_MASTER_PORT
            || self.device_by_port.contains_key(&port)
            || self.connections.contains_key(&port)
            || self.iterators.contains_key(&port)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_mig(
        &mut self,
        remote: u32,
        local: u32,
        msgh_id: i32,
        req: &[u8],
        next_port: &mut u32,
        mem: &mut Memory,
        alloc_vm: &mut impl FnMut(&mut Memory, u64) -> Option<u64>,
    ) -> Option<Vec<u8>> {
        if local == 0 {
            return None;
        }
        // IOServiceGetMatchingService / IOServiceGetMatchingServices on IO_MASTER_PORT
        if remote == IO_MASTER_PORT {
            let req_str = String::from_utf8_lossy(req);
            let dev = if req_str.contains("IOMobileFramebuffer") || req_str.contains("AppleCLCD") {
                IoDevice::Display
            } else if req_str.contains("IOSurfaceRoot") {
                IoDevice::SurfaceRoot
            } else if req_str.contains("AppleKeyStore") {
                IoDevice::KeyStore
            } else if req_str.contains("IOPM") || req_str.contains("Charger") {
                IoDevice::Power
            } else {
                IoDevice::PlatformExpert
            };
            let dev_port = *self.registry.get(&dev).unwrap_or(&0);
            if msgh_id == 2800 || msgh_id == 2849 || msgh_id == 2875 {
                // Return iterator or direct service port
                if msgh_id == 2875 || msgh_id == 2800 {
                    return Some(port_mig_reply(local, msgh_id + 100, dev_port));
                }
                let iter_port = *next_port;
                *next_port += 4;
                self.iterators.insert(iter_port, vec![dev_port]);
                return Some(port_mig_reply(local, msgh_id + 100, iter_port));
            }
            return Some(port_mig_reply(local, msgh_id + 100, dev_port));
        }

        // IOIteratorNext (2802)
        if let Some(items) = self.iterators.get_mut(&remote) {
            if msgh_id == 2802 {
                let next = items.pop().unwrap_or(0);
                return Some(port_mig_reply(local, msgh_id + 100, next));
            }
            return Some(simple_mig_reply(local, msgh_id + 100, 0));
        }

        // IOServiceOpen (2862) / IORegistryEntryCreateCFProperty (2814/2850) on device port
        if let Some(&dev) = self.device_by_port.get(&remote) {
            if msgh_id == 2862 {
                let conn_port = *next_port;
                *next_port += 4;
                let conn = match dev {
                    IoDevice::Display => IoConnection::Display,
                    IoDevice::SurfaceRoot => IoConnection::SurfaceRoot,
                    IoDevice::KeyStore => IoConnection::KeyStore,
                    _ => IoConnection::Power,
                };
                self.connections.insert(conn_port, conn);
                return Some(port_mig_reply(local, msgh_id + 100, conn_port));
            }
            // Return XML plist properties for IOPlatformExpertDevice / Display
            if matches!(msgh_id, 2814 | 2850 | 2851) {
                let xml = self.device_properties_xml(dev);
                return Some(iokit_data_reply(local, msgh_id + 100, xml.as_bytes()));
            }
            return Some(simple_mig_reply(local, msgh_id + 100, 0));
        }

        // IOConnectCallMethod (2865) on open user client connection
        if let Some(&conn) = self.connections.get(&remote) {
            if msgh_id == 2865 && req.len() >= 44 {
                let selector = u32::from_le_bytes(req[32..36].try_into().unwrap());
                return Some(self.handle_connect_method(
                    conn,
                    local,
                    msgh_id + 100,
                    selector,
                    mem,
                    alloc_vm,
                ));
            }
            return Some(simple_mig_reply(local, msgh_id + 100, 0));
        }

        Some(simple_mig_reply(local, msgh_id + 100, 0))
    }

    fn device_properties_xml(&self, dev: IoDevice) -> String {
        match dev {
            IoDevice::PlatformExpert | IoDevice::Root => {
                r#"<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict><key>model</key><data>RDIwQVAA</data><key>platform-name</key><data>dDgwMTUA</data><key>target-type</key><data>RDIwAA==</data><key>IOPlatformSerialNumber</key><string>F2LIPHONE8A11</string><key>IOPlatformUUID</key><string>11111111-2222-3333-4444-555555555555</string></dict></plist>"#.to_string()
            }
            IoDevice::Display => {
                format!(
                    r#"<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict><key>Width</key><integer>{}</integer><key>Height</key><integer>{}</integer><key>CanvasWidth</key><integer>{}</integer><key>CanvasHeight</key><integer>{}</integer></dict></plist>"#,
                    IPHONE8_FB_WIDTH, IPHONE8_FB_HEIGHT, IPHONE8_FB_WIDTH, IPHONE8_FB_HEIGHT
                )
            }
            _ => r#"<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict></dict></plist>"#.to_string(),
        }
    }

    fn handle_connect_method(
        &mut self,
        conn: IoConnection,
        local: u32,
        reply_id: i32,
        selector: u32,
        mem: &mut Memory,
        alloc_vm: &mut impl FnMut(&mut Memory, u64) -> Option<u64>,
    ) -> Vec<u8> {
        match (conn, selector) {
            (IoConnection::Display, 3) => {
                // IOMobileFramebufferGetLayerDefaultSurface -> 750x1334 BGRA IOSurface ID
                let id = self.ensure_default_fb(mem, alloc_vm).unwrap_or(1);
                iokit_scalar_reply(local, reply_id, &[id as u64])
            }
            (IoConnection::Display, 4) => {
                self.swap_id = self.swap_id.wrapping_add(1).max(1);
                iokit_scalar_reply(local, reply_id, &[self.swap_id as u64])
            }
            (IoConnection::Display, 8) => {
                iokit_scalar_reply(local, reply_id, &[IPHONE8_FB_WIDTH as u64, IPHONE8_FB_HEIGHT as u64])
            }
            (IoConnection::SurfaceRoot, 0) => {
                // IOSurfaceRootUserClient::create_surface
                let id = self.alloc_surface(IPHONE8_FB_WIDTH, IPHONE8_FB_HEIGHT, mem, alloc_vm).unwrap_or(1);
                iokit_scalar_reply(local, reply_id, &[id as u64])
            }
            (IoConnection::KeyStore, _) => {
                // Unlocked device state
                iokit_scalar_reply(local, reply_id, &[0])
            }
            _ => iokit_scalar_reply(local, reply_id, &[]),
        }
    }

    pub fn ensure_default_fb(
        &mut self,
        mem: &mut Memory,
        alloc_vm: &mut impl FnMut(&mut Memory, u64) -> Option<u64>,
    ) -> Option<u32> {
        if let Some(id) = self.default_fb_surface {
            return Some(id);
        }
        let id = self.alloc_surface(IPHONE8_FB_WIDTH, IPHONE8_FB_HEIGHT, mem, alloc_vm)?;
        self.default_fb_surface = Some(id);
        Some(id)
    }

    pub fn alloc_surface(
        &mut self,
        width: u32,
        height: u32,
        mem: &mut Memory,
        alloc_vm: &mut impl FnMut(&mut Memory, u64) -> Option<u64>,
    ) -> Option<u32> {
        let stride = width.checked_mul(4)?;
        let alloc_size = stride.checked_mul(height)?;
        let shared_info = alloc_vm(mem, 16384)?;
        let address = alloc_vm(mem, alloc_size as u64)?;
        let id = self.next_surface_id;
        self.next_surface_id += 1;
        self.surfaces.insert(
            id,
            IoSurface64 {
                id,
                address,
                shared_info,
                width,
                height,
                stride,
                bytes_per_element: 4,
                pixel_format: BGRA_FOURCC,
                alloc_size,
                seed: 0,
            },
        );
        Some(id)
    }
}

fn iokit_scalar_reply(local: u32, reply_id: i32, scalars: &[u64]) -> Vec<u8> {
    let mut rep = simple_mig_reply(local, reply_id, 0);
    rep.extend_from_slice(&(scalars.len() as u32).to_le_bytes());
    for &s in scalars {
        rep.extend_from_slice(&s.to_le_bytes());
    }
    rep.extend_from_slice(&0u32.to_le_bytes()); // inline struct out len = 0
    let sz = rep.len() as u32;
    rep[4..8].copy_from_slice(&sz.to_le_bytes());
    rep
}

fn iokit_data_reply(local: u32, reply_id: i32, data: &[u8]) -> Vec<u8> {
    let mut rep = simple_mig_reply(local, reply_id, 0);
    rep.extend_from_slice(&(data.len() as u32).to_le_bytes());
    rep.extend_from_slice(data);
    while rep.len() % 4 != 0 {
        rep.push(0);
    }
    let sz = rep.len() as u32;
    rep[4..8].copy_from_slice(&sz.to_le_bytes());
    rep
}
