//! Exact first-fit partition of a directed contact graph for lab GPU sessions.
//! A one-way call constrains *both* schedules, not both address books.
use super::*;

struct DayGroups {
    // One colour in order of the shuffled permutation, and degrees in id order.
    colours: Vec<i32>,
    received: Vec<i32>,
}

fn first_fit(links: ArrayView2<'_, i32>, perm: &[i32]) -> Result<DayGroups, &'static str> {
    let n = links.nrows();
    if n < 1 || n > i32::MAX as usize || links.ncols() == 0 || perm.len() != n {
        return Err("Wrong schedule size");
    }
    let mut rank = vec![usize::MAX; n];
    for (i, &id) in perm.iter().enumerate() {
        let a = id as usize;
        if a >= n || rank[a] != usize::MAX {
            return Err("Invalid daily shuffle");
        }
        rank[a] = i;
    }
    // A bit denotes a forbidden colour, never an incoming capacity. A
    // vertex with degree above 128 is legal; spill any high colour.
    let mut prior = vec![0u128; n];
    let mut wide: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut marks = vec![usize::MAX; n];
    let mut colours = vec![0i32; n];
    let mut received = vec![0i32; n];
    let mut seen = vec![usize::MAX; n];
    for (i, &who) in perm.iter().enumerate() {
        let a = who as usize;
        let mut used = prior[a];
        let row = links.row(a);
        for &peer in row {
            if peer == -1 { continue; }
            let p = peer as usize;
            if p >= n || p == a || seen[p] == i {
                return Err("Malformed directed contacts");
            }
            seen[p] = i;
            received[p] += 1;
            if rank[p] < i {
                let colour = colours[rank[p]] as usize;
                if colour < 128 { used |= 1u128 << colour; }
                else { marks[colour] = i; }
            }
        }
        let mut chosen = used.trailing_ones() as usize;
        if chosen >= 128 {
            for &colour in &wide[a] { marks[colour] = i; }
            while chosen < n && marks[chosen] == i { chosen += 1; }
        }
        if chosen > i { return Err("No available colour"); }
        colours[i] = chosen as i32;
        // The later endpoint may not know us. Record only the constraint.
        for &peer in row {
            if peer == -1 { continue; }
            let p = peer as usize;
            if rank[p] > i {
                if chosen < 128 { prior[p] |= 1u128 << chosen; }
                else { wide[p].push(chosen); }
            }
        }
    }
    Ok(DayGroups { colours, received })
}

#[pyfunction]
pub(super) fn lab_directed_groups(
    py: Python<'_>,
    links: PyReadonlyArray2<'_, i32>,
    perm: PyReadonlyArray1<'_, i32>,
) -> PyResult<PyObject> {
    let day = first_fit(links.as_array(), perm.as_slice()?).map_err(PyValueError::new_err)?;
    Ok((day.colours.into_pyarray_bound(py), day.received.into_pyarray_bound(py)).into_py(py))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    #[test]
    fn one_way_and_many_incoming_need_no_reciprocal_slot() {
        let links = array![[2], [2], [-1], [2], [2]];
        let t = first_fit(links.view(), &[0,2,4,1,3]).unwrap();
        assert_eq!(t.colours, [0,1,0,0,0]);
        assert_eq!(t.received, [0,0,4,0,0]);
        assert_eq!(links[[2,0]], -1);
        assert!(first_fit(links.view(), &[0,2,4,1,1]).is_err());
    }

    #[test]
    fn one_way_tournament_spills_instead_of_truncating_the_market() {
        let n = 141;
        let graph = Array2::from_shape_fn((n, (n-1)/2), |(a, k)| ((a+k+1)%n) as i32);
        let sequence = (0..n as i32).rev().collect::<Vec<_>>();
        let t = first_fit(graph.view(), &sequence).unwrap();
        assert_eq!(t.colours, (0..n as i32).collect::<Vec<_>>());
        assert_eq!(t.received, vec![70;n]);
    }

    #[test]
    fn reject_corrupt_book_including_end_sentinels() {
        for links in [array![[1,1],[-1,-1]], array![[0,1],[-1,-1]],
                      array![[2,-1],[-1,-1]], array![[-2,-1],[-1,-1]]] {
            assert!(first_fit(links.view(), &[0,1]).is_err());
        }
    }
}
