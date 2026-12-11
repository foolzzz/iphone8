//! XPC v5 (iOS 11 / Darwin 17) wire protocol codec for Mach message payloads.

use std::collections::BTreeMap;

pub const XPC_MAGIC: u32 = 0x4058_5043; // "CPX@" in little-endian ('C' 'P' 'X' '@' -> 0x40585043)
pub const XPC_VERSION_5: u32 = 5;
pub const XPC_VERSION_3: u32 = 3;

pub const XPC_MSG_CONNECT: u32 = 0x7730_3074; // "t00w"
pub const XPC_MSG_REQUEST: u32 = 0x1000_0000;
pub const XPC_MSG_REPLY: u32 = 0x2000_0000;
pub const XPC_MSG_WANTS_REPLY: u32 = 0x4000_0000;

pub const TYPE_NULL: u32 = 0x1000;
pub const TYPE_BOOL: u32 = 0x2000;
pub const TYPE_INT64: u32 = 0x3000;
pub const TYPE_UINT64: u32 = 0x4000;
pub const TYPE_DOUBLE: u32 = 0x5000;
pub const TYPE_POINTER: u32 = 0x6000;
pub const TYPE_DATE: u32 = 0x7000;
pub const TYPE_DATA: u32 = 0x8000;
pub const TYPE_STRING: u32 = 0x9000;
pub const TYPE_UUID: u32 = 0xa000;
pub const TYPE_FD: u32 = 0xb000;
pub const TYPE_SHMEM: u32 = 0xc000;
pub const TYPE_MACH_SEND: u32 = 0xd000;
pub const TYPE_ARRAY: u32 = 0xe000;
pub const TYPE_DICTIONARY: u32 = 0xf000;
pub const TYPE_ERROR: u32 = 0x10000;
pub const TYPE_MACH_RECV: u32 = 0x18000;

#[derive(Debug, Clone, PartialEq)]
pub enum XpcValue {
    Null,
    Bool(bool),
    Int64(i64),
    UInt64(u64),
    Double(f64),
    Date(i64),
    Data(Vec<u8>),
    String(String),
    Uuid([u8; 16]),
    Shmem(u64),
    MachSend,
    MachRecv,
    Array(Vec<XpcValue>),
    Dictionary(BTreeMap<String, XpcValue>),
}

impl XpcValue {
    pub fn dict(entries: impl IntoIterator<Item = (&'static str, XpcValue)>) -> Self {
        let mut map = BTreeMap::new();
        for (k, v) in entries {
            map.insert(k.to_string(), v);
        }
        XpcValue::Dictionary(map)
    }

    pub fn as_dict(&self) -> Option<&BTreeMap<String, XpcValue>> {
        match self {
            XpcValue::Dictionary(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            XpcValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            XpcValue::Int64(v) => Some(*v),
            XpcValue::UInt64(v) => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            XpcValue::UInt64(v) => Some(*v),
            XpcValue::Int64(v) => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            XpcValue::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

fn read_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

fn read_u64(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}

fn align4(n: usize) -> usize {
    (n + 3) & !3
}

/// Decodes an XPC wire payload (`magic + version + root object`), accepting both v5 (iOS 11) and v3.
pub fn decode_xpc_message(bytes: &[u8]) -> Option<(u32, XpcValue)> {
    if bytes.len() < 12 {
        return None;
    }
    let magic = read_u32(bytes, 0)?;
    if magic != XPC_MAGIC {
        return None;
    }
    let version = read_u32(bytes, 4)?;
    if version != XPC_VERSION_5 && version != XPC_VERSION_3 {
        return None;
    }
    let (val, _) = decode_value(&bytes[8..])?;
    Some((version, val))
}

fn decode_value(bytes: &[u8]) -> Option<(XpcValue, usize)> {
    let kind = read_u32(bytes, 0)?;
    match kind {
        TYPE_NULL => Some((XpcValue::Null, 4)),
        TYPE_BOOL => {
            let v = read_u32(bytes, 4)?;
            Some((XpcValue::Bool(v != 0), 8))
        }
        TYPE_INT64 => {
            let v = read_u64(bytes, 4)? as i64;
            Some((XpcValue::Int64(v), 12))
        }
        TYPE_UINT64 | TYPE_POINTER => {
            let v = read_u64(bytes, 4)?;
            Some((XpcValue::UInt64(v), 12))
        }
        TYPE_DOUBLE => {
            let v = f64::from_bits(read_u64(bytes, 4)?);
            Some((XpcValue::Double(v), 12))
        }
        TYPE_DATE => {
            let v = read_u64(bytes, 4)? as i64;
            Some((XpcValue::Date(v), 12))
        }
        TYPE_SHMEM => {
            let sz = read_u64(bytes, 4)?;
            Some((XpcValue::Shmem(sz), 12))
        }
        TYPE_MACH_SEND | TYPE_FD => Some((XpcValue::MachSend, 4)),
        TYPE_MACH_RECV => Some((XpcValue::MachRecv, 4)),
        TYPE_UUID => {
            let mut u = [0u8; 16];
            u.copy_from_slice(bytes.get(4..20)?);
            Some((XpcValue::Uuid(u), 20))
        }
        TYPE_DATA => {
            let len = read_u32(bytes, 4)? as usize;
            let raw = bytes.get(8..8 + len)?.to_vec();
            Some((XpcValue::Data(raw), 8 + align4(len)))
        }
        TYPE_STRING => {
            let len = read_u32(bytes, 4)? as usize;
            let raw = bytes.get(8..8 + len)?;
            let trimmed = raw.strip_suffix(&[0]).unwrap_or(raw);
            let s = String::from_utf8_lossy(trimmed).into_owned();
            Some((XpcValue::String(s), 8 + align4(len)))
        }
        TYPE_ARRAY => {
            let payload_len = read_u32(bytes, 4)? as usize;
            let count = read_u32(bytes, 8)? as usize;
            let end = 8usize.checked_add(payload_len)?;
            if end > bytes.len() || count > 4096 {
                return None;
            }
            let mut cur = 12usize;
            let mut items = Vec::with_capacity(count);
            for _ in 0..count {
                let (item, used) = decode_value(&bytes[cur..end])?;
                items.push(item);
                cur += used;
            }
            Some((XpcValue::Array(items), align4(end)))
        }
        TYPE_DICTIONARY | TYPE_ERROR => {
            let payload_len = read_u32(bytes, 4)? as usize;
            let count = read_u32(bytes, 8)? as usize;
            let end = 8usize.checked_add(payload_len)?;
            if end > bytes.len() || count > 4096 {
                return None;
            }
            let mut cur = 12usize;
            let mut map = BTreeMap::new();
            for _ in 0..count {
                let tail = bytes.get(cur..end)?;
                let nul = tail.iter().position(|&b| b == 0)?;
                let key = String::from_utf8_lossy(&tail[..nul]).into_owned();
                cur += align4(nul + 1);
                let (val, used) = decode_value(&bytes[cur..end])?;
                map.insert(key, val);
                cur += used;
            }
            Some((XpcValue::Dictionary(map), align4(end)))
        }
        _ => None,
    }
}

/// Encodes an XPC value into an iOS 11 XPC v5 wire payload (`magic + version + object`).
pub fn encode_xpc_message(version: u32, val: &XpcValue) -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(&XPC_MAGIC.to_le_bytes());
    out.extend_from_slice(&version.to_le_bytes());
    encode_value(&mut out, val);
    out
}

fn encode_value(out: &mut Vec<u8>, val: &XpcValue) {
    match val {
        XpcValue::Null => out.extend_from_slice(&TYPE_NULL.to_le_bytes()),
        XpcValue::Bool(b) => {
            out.extend_from_slice(&TYPE_BOOL.to_le_bytes());
            out.extend_from_slice(&u32::from(*b).to_le_bytes());
        }
        XpcValue::Int64(v) => {
            out.extend_from_slice(&TYPE_INT64.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        XpcValue::UInt64(v) => {
            out.extend_from_slice(&TYPE_UINT64.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        XpcValue::Double(v) => {
            out.extend_from_slice(&TYPE_DOUBLE.to_le_bytes());
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        XpcValue::Date(v) => {
            out.extend_from_slice(&TYPE_DATE.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        XpcValue::Shmem(sz) => {
            out.extend_from_slice(&TYPE_SHMEM.to_le_bytes());
            out.extend_from_slice(&sz.to_le_bytes());
        }
        XpcValue::MachSend => out.extend_from_slice(&TYPE_MACH_SEND.to_le_bytes()),
        XpcValue::MachRecv => out.extend_from_slice(&TYPE_MACH_RECV.to_le_bytes()),
        XpcValue::Uuid(u) => {
            out.extend_from_slice(&TYPE_UUID.to_le_bytes());
            out.extend_from_slice(u);
        }
        XpcValue::Data(d) => {
            out.extend_from_slice(&TYPE_DATA.to_le_bytes());
            out.extend_from_slice(&(d.len() as u32).to_le_bytes());
            out.extend_from_slice(d);
            out.resize(align4(out.len()), 0);
        }
        XpcValue::String(s) => {
            let b = s.as_bytes();
            let len = (b.len() + 1) as u32;
            out.extend_from_slice(&TYPE_STRING.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(b);
            out.push(0);
            out.resize(align4(out.len()), 0);
        }
        XpcValue::Array(items) => {
            out.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
            let size_pos = out.len();
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for item in items {
                encode_value(out, item);
            }
            let payload_len = (out.len() - size_pos - 4) as u32;
            out[size_pos..size_pos + 4].copy_from_slice(&payload_len.to_le_bytes());
        }
        XpcValue::Dictionary(map) => {
            out.extend_from_slice(&TYPE_DICTIONARY.to_le_bytes());
            let size_pos = out.len();
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(map.len() as u32).to_le_bytes());
            for (k, v) in map {
                out.extend_from_slice(k.as_bytes());
                out.push(0);
                out.resize(align4(out.len()), 0);
                encode_value(out, v);
            }
            let payload_len = (out.len() - size_pos - 4) as u32;
            out[size_pos..size_pos + 4].copy_from_slice(&payload_len.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xpc_v5_dictionary_roundtrip() {
        let msg = XpcValue::dict([
            ("subsystem", XpcValue::UInt64(3)),
            ("routine", XpcValue::UInt64(207)),
            ("name", XpcValue::String("com.apple.cfprefsd.agent".into())),
            ("ok", XpcValue::Bool(true)),
            ("port", XpcValue::MachSend),
            ("nums", XpcValue::Array(vec![XpcValue::Int64(-42), XpcValue::UInt64(16384)])),
            ("blob", XpcValue::Data(vec![1, 2, 3, 4, 5])),
        ]);
        let wire = encode_xpc_message(XPC_VERSION_5, &msg);
        let (ver, decoded) = decode_xpc_message(&wire).expect("decode xpc v5");
        assert_eq!(ver, XPC_VERSION_5);
        assert_eq!(decoded, msg);
    }
}
