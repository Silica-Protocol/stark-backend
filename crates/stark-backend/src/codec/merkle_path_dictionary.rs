//! Experimental, opt-in lossless dictionary encoding for 32-byte Merkle path nodes.
//!
//! This is NOT a proof codec or a verifier. The caller supplies the expected flattened
//! node count from the trusted proof shape, reconstructs paths in their original order,
//! decodes canonical field elements, and runs the unchanged native proof verifier.
//! Format: u32 LE unique count, first-occurrence dictionary of 32-byte nodes, then
//! one index per node (u8 for <=256 entries, otherwise u16 LE). No trailing bytes.
//! An enclosing protocol must identify the format/version; the existing codec is unchanged.

use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, ErrorKind},
};

pub type PathNode = [u8; 32];

/// Research cap, independent of any untrusted wire length.
pub const MAX_PATH_NODES: usize = 65_536;

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}

fn index_width(unique: usize) -> usize {
    if unique <= 256 { 1 } else { 2 }
}

/// Encode the flattened path nodes in first-occurrence order.
pub fn encode(nodes: &[PathNode]) -> io::Result<Vec<u8>> {
    if nodes.len() > MAX_PATH_NODES {
        return Err(invalid("path node limit exceeded"));
    }
    let mut lookup = BTreeMap::new();
    let mut dictionary = Vec::new();
    let mut indices = Vec::with_capacity(nodes.len());
    for node in nodes {
        let index = *lookup.entry(*node).or_insert_with(|| {
            let index = dictionary.len();
            dictionary.push(*node);
            index
        });
        indices.push(index);
    }
    let width = index_width(dictionary.len());
    let mut out = Vec::with_capacity(4 + dictionary.len() * 32 + nodes.len() * width);
    out.extend_from_slice(&(dictionary.len() as u32).to_le_bytes());
    for node in dictionary {
        out.extend_from_slice(&node);
    }
    for index in indices {
        if width == 1 {
            out.push(index as u8);
        } else {
            out.extend_from_slice(&(index as u16).to_le_bytes());
        }
    }
    Ok(out)
}

/// Decode exactly the caller-supplied number of nodes, rejecting noncanonical encodings.
/// The expected count must come from validated proof geometry, not from the wire.
pub fn decode(bytes: &[u8], expected_count: usize) -> io::Result<Vec<PathNode>> {
    if expected_count > MAX_PATH_NODES {
        return Err(invalid("path node limit exceeded"));
    }
    let header: [u8; 4] = bytes.get(..4)
        .ok_or_else(|| invalid("truncated dictionary header"))?
        .try_into().map_err(|_| invalid("invalid dictionary header"))?;
    let unique = u32::from_le_bytes(header) as usize;
    if unique > expected_count || (unique == 0) != (expected_count == 0) {
        return Err(invalid("invalid dictionary count"));
    }
    // Counts are bounded above before calculating lengths or allocating.
    let width = index_width(unique);
    let dictionary_end = 4 + unique * 32;
    if bytes.len() != dictionary_end + expected_count * width {
        return Err(invalid("incorrect encoded path length"));
    }
    let mut dictionary = Vec::with_capacity(unique);
    let mut seen = BTreeSet::new();
    for chunk in bytes[4..dictionary_end].chunks_exact(32) {
        let node: PathNode = chunk.try_into().map_err(|_| invalid("invalid node length"))?;
        if !seen.insert(node) {
            return Err(invalid("duplicate dictionary entry"));
        }
        dictionary.push(node);
    }
    let mut next = 0;
    let mut nodes = Vec::with_capacity(expected_count);
    for chunk in bytes[dictionary_end..].chunks_exact(width) {
        let index = if width == 1 {
            chunk[0] as usize
        } else {
            u16::from_le_bytes([chunk[0], chunk[1]]) as usize
        };
        if index >= unique || index > next {
            return Err(invalid("invalid or noncanonical dictionary index"));
        }
        if index == next {
            next += 1;
        }
        nodes.push(dictionary[index]);
    }
    if next != unique {
        return Err(invalid("unused dictionary entries"));
    }
    Ok(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(i: u32) -> PathNode {
        let mut result = [0; 32];
        result[..4].copy_from_slice(&i.to_le_bytes());
        result
    }

    #[test]
    fn roundtrip_and_canonical_order() {
        let nodes = [node(7), node(2), node(7), node(9), node(2)];
        let bytes = encode(&nodes).unwrap();
        assert_eq!(&bytes[..4], &3u32.to_le_bytes());
        assert_eq!(&bytes[4..36], &node(7));
        assert_eq!(&bytes[100..], &[0, 1, 0, 2, 1]);
        assert_eq!(decode(&bytes, nodes.len()).unwrap(), nodes);
        assert_eq!(encode(&decode(&bytes, nodes.len()).unwrap()).unwrap(), bytes);
        assert_eq!(decode(&encode(&[]).unwrap(), 0).unwrap(), Vec::<PathNode>::new());
    }

    #[test]
    fn index_width_boundaries() {
        for count in [1, 255, 256, 257, MAX_PATH_NODES] {
            let nodes: Vec<_> = (0..count as u32).map(node).collect();
            let bytes = encode(&nodes).unwrap();
            let width = if count <= 256 { 1 } else { 2 };
            assert_eq!(bytes.len(), 4 + count * (32 + width));
            assert_eq!(decode(&bytes, count).unwrap(), nodes);
        }
    }

    #[test]
    fn rejects_truncation_trailing_and_shape_mismatch() {
        let bytes = encode(&[node(1), node(2), node(1)]).unwrap();
        for len in 0..bytes.len() {
            assert!(decode(&bytes[..len], 3).is_err());
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(decode(&trailing, 3).is_err());
        for count in [0, 1, 2, 4, MAX_PATH_NODES + 1] {
            assert!(decode(&bytes, count).is_err());
        }
        assert!(decode(&u32::MAX.to_le_bytes(), 3).is_err());
        assert!(encode(&vec![node(0); MAX_PATH_NODES + 1]).is_err());
    }

    #[test]
    fn rejects_duplicate_unused_and_out_of_order_entries() {
        let bytes = encode(&[node(1), node(2), node(1)]).unwrap();
        let mut duplicate = bytes.clone();
        duplicate[36..68].copy_from_slice(&node(1));
        assert!(decode(&duplicate, 3).is_err());
        for indices in [[1, 0, 1], [0, 0, 0], [0, 2, 1]] {
            let mut invalid = bytes.clone();
            invalid[68..].copy_from_slice(&indices);
            assert!(decode(&invalid, 3).is_err());
        }
    }

    #[test]
    fn repetitive_paths_save_bytes() {
        let nodes: Vec<_> = (0..3370).map(|i| node(i % 2599)).collect();
        let encoded = encode(&nodes).unwrap();
        assert_eq!(encoded.len(), 89_912);
        assert_eq!(decode(&encoded, nodes.len()).unwrap(), nodes);
    }
}
