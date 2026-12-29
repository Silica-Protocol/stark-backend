//! Position-based Merkle frontier experiment.
//!
//! Query indices must come from the verifier's transcript and depth from trusted
//! proof geometry. Only missing sibling nodes are transmitted, in level-major,
//! ascending-position order. Opened leaf digests are recomputed by the caller.
//! This is not a standalone verifier: reconstruct paths and verify the original proof.

use std::{collections::{BTreeMap, BTreeSet}, io};

const MAX_QUERIES: usize = 4096;
const MAX_DEPTH: usize = 31;

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn positions(depth: usize, indices: &[u32]) -> io::Result<BTreeSet<u32>> {
    if depth > MAX_DEPTH || indices.is_empty() || indices.len() > MAX_QUERIES {
        return Err(invalid("unsupported Merkle geometry"));
    }
    if indices.iter().any(|&i| u64::from(i) >= (1u64 << depth)) {
        return Err(invalid("query outside tree"));
    }
    Ok(indices.iter().copied().collect())
}

/// Exact number of frontier nodes, derived without trusting any wire length.
pub fn frontier_len(depth: usize, indices: &[u32]) -> io::Result<usize> {
    let mut active = positions(depth, indices)?;
    let mut count = 0;
    for _ in 0..depth {
        count += active.iter().filter(|&&i| !active.contains(&(i ^ 1))).count();
        active = active.iter().map(|&i| i >> 1).collect();
    }
    Ok(count)
}

/// Extract the canonical frontier from ordinary authentication paths.
/// Conflicting repeated positions are rejected. Use expand + original path equality
/// to check consistency with the recomputed opened leaf hashes before encoding.
pub fn extract<D: Copy + Eq>(
    depth: usize, indices: &[u32], paths: &[Vec<D>],
) -> io::Result<Vec<D>> {
    let mut active = positions(depth, indices)?;
    if paths.len() != indices.len() || paths.iter().any(|p| p.len() != depth) {
        return Err(invalid("path shape mismatch"));
    }
    let mut known = BTreeMap::new();
    for (&index, path) in indices.iter().zip(paths) {
        for (level, &digest) in path.iter().enumerate() {
            let position = (index >> level) ^ 1;
            if let Some(old) = known.insert((level, position), digest) {
                if old != digest { return Err(invalid("conflicting path node")); }
            }
        }
    }
    let mut frontier = Vec::with_capacity(frontier_len(depth, indices)?);
    for level in 0..depth {
        // Ascending missing sibling positions, independent of input query order.
        let missing: BTreeSet<_> = active.iter().map(|&i| i ^ 1)
            .filter(|i| !active.contains(i)).collect();
        for position in missing {
            frontier.push(*known.get(&(level, position)).ok_or_else(|| invalid("missing path node"))?);
        }
        active = active.iter().map(|&i| i >> 1).collect();
    }
    Ok(frontier)
}

/// Reconstruct original ordered paths using recomputed opened leaves.
/// Rejects inconsistent duplicate openings, missing/extra nodes and root mismatch.
pub fn expand<D: Copy + Eq>(
    depth: usize, indices: &[u32], leaves: &[D], frontier: &[D],
    root: D, compress: impl Fn(D, D) -> D,
) -> io::Result<Vec<Vec<D>>> {
    positions(depth, indices)?;
    if leaves.len() != indices.len() || frontier.len() != frontier_len(depth, indices)? {
        return Err(invalid("frontier or leaf shape mismatch"));
    }
    let mut active = BTreeMap::new();
    for (&i, &leaf) in indices.iter().zip(leaves) {
        if let Some(old) = active.insert(i, leaf) {
            if old != leaf { return Err(invalid("conflicting duplicate leaf")); }
        }
    }
    let mut input = frontier.iter().copied();
    let mut paths = vec![Vec::with_capacity(depth); indices.len()];
    for level in 0..depth {
        let missing: BTreeSet<_> = active.keys().map(|&i| i ^ 1)
            .filter(|i| !active.contains_key(i)).collect();
        for i in missing {
            active.insert(i, input.next().ok_or_else(|| invalid("missing frontier node"))?);
        }
        for (&i, path) in indices.iter().zip(&mut paths) {
            path.push(*active.get(&((i >> level) ^ 1)).ok_or_else(|| invalid("missing sibling"))?);
        }
        let mut parents = BTreeMap::new();
        for (&i, &left) in &active {
            if i & 1 == 0 {
                let right = *active.get(&(i + 1)).ok_or_else(|| invalid("missing right node"))?;
                parents.insert(i >> 1, compress(left, right));
            }
        }
        active = parents;
    }
    if input.next().is_some() || active.len() != 1 || active.get(&0) != Some(&root) {
        return Err(invalid("Merkle root or frontier mismatch"));
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Noncryptographic toy hash for structural unit tests only.
    fn hash(a: u64, b: u64) -> u64 { a.wrapping_mul(31).wrapping_add(b) }
    fn fixture(indices: &[u32]) -> (Vec<u64>, Vec<Vec<u64>>, u64) {
        let levels = [vec![1,2,3,4,5,6,7,8], vec![33,97,161,225],
            vec![hash(33,97),hash(161,225)]];
        let paths = indices.iter().map(|&i| (0..3).map(|l| levels[l][((i >> l)^1) as usize]).collect()).collect();
        (indices.iter().map(|&i| levels[0][i as usize]).collect(), paths,
            hash(levels[2][0],levels[2][1]))
    }

    #[test]
    fn all_query_subsets_roundtrip() {
        for mask in 1..256 {
            let mut indices: Vec<u32> = (0..8).filter(|i| mask & (1 << i) != 0).collect();
            indices.reverse();
            indices.push(indices[0]);
            let (leaves, paths, root) = fixture(&indices);
            let frontier = extract(3,&indices,&paths).unwrap();
            assert_eq!(frontier.len(),frontier_len(3,&indices).unwrap());
            assert_eq!(expand(3,&indices,&leaves,&frontier,root,hash).unwrap(),paths);
            if mask == 255 { assert!(frontier.is_empty()); }
        }
    }

    #[test]
    fn canonical_order_independent_of_query_order() {
        let a = [7,0,2,0];
        let b = [0,2,7];
        assert_eq!(extract(3,&a,&fixture(&a).1).unwrap(),extract(3,&b,&fixture(&b).1).unwrap());
    }

    #[test]
    fn rejects_bad_geometry_and_conflicts() {
        for (d,i) in [(32,vec![0]),(3,vec![]),(3,vec![8]),(0,vec![1])] {
            assert!(frontier_len(d,&i).is_err());
        }
        assert!(frontier_len(3,&vec![0;MAX_QUERIES+1]).is_err());
        let indices = [0,0,2];
        let (mut leaves,mut paths,root) = fixture(&indices);
        let frontier = extract(3,&indices,&paths).unwrap();
        leaves[1] += 1;
        assert!(expand(3,&indices,&leaves,&frontier,root,hash).is_err());
        paths[1][0] += 1;
        assert!(extract(3,&indices,&paths).is_err());
    }

    #[test]
    fn rejects_missing_extra_corrupt_and_wrong_root() {
        let indices = [0,2];
        let (leaves,paths,root) = fixture(&indices);
        let frontier = extract(3,&indices,&paths).unwrap();
        assert!(expand(3,&indices,&leaves,&frontier[..frontier.len()-1],root,hash).is_err());
        let mut extra = frontier.clone(); extra.push(0);
        assert!(expand(3,&indices,&leaves,&extra,root,hash).is_err());
        let mut corrupt = frontier.clone(); corrupt[0] += 1;
        assert!(expand(3,&indices,&leaves,&corrupt,root,hash).is_err());
        assert!(expand(3,&indices,&leaves,&frontier,root+1,hash).is_err());
        assert_eq!(expand(0,&[0,0],&[3,3],&[],3,hash).unwrap(),vec![Vec::<u64>::new();2]);
    }
}
