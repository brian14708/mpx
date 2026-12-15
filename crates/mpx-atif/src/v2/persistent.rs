//! Persistent containers used while consolidating branched event streams.

use std::{borrow::Borrow, cmp::Ordering, sync::Arc};

use super::wire::Step;

#[derive(Debug)]
struct MapNode<K, V> {
    key: Arc<K>,
    value: Arc<V>,
    left: Option<Arc<Self>>,
    right: Option<Arc<Self>>,
    height: u16,
}

/// An immutable AVL map. Cloning shares the whole tree; insertion copies only the search path.
#[derive(Debug, Clone)]
pub(super) struct PersistentMap<K, V> {
    root: Option<Arc<MapNode<K, V>>>,
}

impl<K, V> Default for PersistentMap<K, V> {
    fn default() -> Self {
        Self { root: None }
    }
}

impl<K, V> PersistentMap<K, V> {
    #[cfg(test)]
    fn height(&self) -> u16 {
        self.root.as_ref().map_or(0, |node| node.height)
    }
}

impl<K, V> PersistentMap<K, V>
where
    K: Ord + Clone,
    V: Clone,
{
    /// Returns the value associated with `key`.
    pub(super) fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let mut cursor = self.root.as_deref();
        while let Some(node) = cursor {
            match key.cmp(node.key.as_ref().borrow()) {
                Ordering::Less => cursor = node.left.as_deref(),
                Ordering::Greater => cursor = node.right.as_deref(),
                Ordering::Equal => return Some(node.value.as_ref()),
            }
        }
        None
    }

    /// Inserts or replaces `key`, preserving all previously cloned versions.
    pub(super) fn insert(&mut self, key: K, value: V) {
        self.root = Some(insert_map_node(self.root.take(), key, value));
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.root.as_ref().map_or(0, |node| node.len())
    }
}

impl<K, V> MapNode<K, V> {
    fn child_height(node: Option<&Self>) -> u16 {
        node.map_or(0, |node| node.height)
    }

    fn new(
        key: Arc<K>,
        value: Arc<V>,
        left: Option<Arc<Self>>,
        right: Option<Arc<Self>>,
    ) -> Arc<Self> {
        let height =
            1 + Self::child_height(left.as_deref()).max(Self::child_height(right.as_deref()));
        Arc::new(Self {
            key,
            value,
            left,
            right,
            height,
        })
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        1 + self.left.as_ref().map_or(0, |node| node.len())
            + self.right.as_ref().map_or(0, |node| node.len())
    }
}

fn insert_map_node<K, V>(node: Option<Arc<MapNode<K, V>>>, key: K, value: V) -> Arc<MapNode<K, V>>
where
    K: Ord + Clone,
    V: Clone,
{
    let Some(node) = node else {
        return MapNode::new(Arc::new(key), Arc::new(value), None, None);
    };
    match key.cmp(node.key.as_ref()) {
        Ordering::Equal => MapNode::new(
            Arc::new(key),
            Arc::new(value),
            node.left.clone(),
            node.right.clone(),
        ),
        Ordering::Less => {
            let left = insert_map_node(node.left.clone(), key, value);
            balance_map_node(
                node.key.clone(),
                node.value.clone(),
                Some(left),
                node.right.clone(),
            )
        }
        Ordering::Greater => {
            let right = insert_map_node(node.right.clone(), key, value);
            balance_map_node(
                node.key.clone(),
                node.value.clone(),
                node.left.clone(),
                Some(right),
            )
        }
    }
}

fn balance_map_node<K, V>(
    key: Arc<K>,
    value: Arc<V>,
    left: Option<Arc<MapNode<K, V>>>,
    right: Option<Arc<MapNode<K, V>>>,
) -> Arc<MapNode<K, V>>
where
    K: Clone,
    V: Clone,
{
    let left_height = MapNode::child_height(left.as_deref());
    let right_height = MapNode::child_height(right.as_deref());
    if left_height > right_height + 1 {
        let left_node = left.as_ref().expect("balanced map has a left child");
        if MapNode::child_height(left_node.left.as_deref())
            >= MapNode::child_height(left_node.right.as_deref())
        {
            let new_right = MapNode::new(key, value, left_node.right.clone(), right);
            return MapNode::new(
                left_node.key.clone(),
                left_node.value.clone(),
                left_node.left.clone(),
                Some(new_right),
            );
        }
        let pivot = left_node
            .right
            .as_ref()
            .expect("double rotation has a right pivot");
        let new_left = MapNode::new(
            left_node.key.clone(),
            left_node.value.clone(),
            left_node.left.clone(),
            pivot.left.clone(),
        );
        let new_right = MapNode::new(key, value, pivot.right.clone(), right);
        return MapNode::new(
            pivot.key.clone(),
            pivot.value.clone(),
            Some(new_left),
            Some(new_right),
        );
    }
    if right_height > left_height + 1 {
        let right_node = right.as_ref().expect("balanced map has a right child");
        if MapNode::child_height(right_node.right.as_deref())
            >= MapNode::child_height(right_node.left.as_deref())
        {
            let new_left = MapNode::new(key, value, left, right_node.left.clone());
            return MapNode::new(
                right_node.key.clone(),
                right_node.value.clone(),
                Some(new_left),
                right_node.right.clone(),
            );
        }
        let pivot = right_node
            .left
            .as_ref()
            .expect("double rotation has a left pivot");
        let new_left = MapNode::new(key, value, left, pivot.left.clone());
        let new_right = MapNode::new(
            right_node.key.clone(),
            right_node.value.clone(),
            pivot.right.clone(),
            right_node.right.clone(),
        );
        return MapNode::new(
            pivot.key.clone(),
            pivot.value.clone(),
            Some(new_left),
            Some(new_right),
        );
    }
    MapNode::new(key, value, left, right)
}

/// A step plus the trajectory ordinal that first introduced it.
#[derive(Debug, Clone)]
pub(super) struct RecordedStep {
    pub(super) step: Step,
    pub(super) owner: usize,
}

#[derive(Debug, Clone)]
enum StepNode {
    Leaf(Vec<Arc<RecordedStep>>),
    Branch {
        left: Option<Arc<Self>>,
        right: Option<Arc<Self>>,
        len: usize,
        height: u16,
    },
}

/// An immutable sequence of recorded steps backed by a balanced tree of small leaves.
///
/// Cloning a machine snapshot shares every unchanged leaf and branch. Pushing or editing a
/// step copies only the root-to-leaf path and, when shared, the edited step itself.
#[derive(Debug, Clone, Default)]
pub(super) struct PersistentSteps {
    root: Option<Arc<StepNode>>,
    len: usize,
}

const STEP_LEAF_CAPACITY: usize = 32;

impl PersistentSteps {
    /// Number of steps in the sequence.
    pub(super) const fn len(&self) -> usize {
        self.len
    }

    /// Borrows the step at `index`.
    pub(super) fn get(&self, index: usize) -> Option<&Step> {
        self.get_record(index).map(|record| &record.step)
    }

    /// Borrows the recorded step at `index`, including its introducing trajectory.
    pub(super) fn get_record(&self, index: usize) -> Option<&RecordedStep> {
        get_step_node(self.root.as_deref(), index)
    }

    /// Returns whether both sequences hold the exact same recorded step object at the indexes.
    #[cfg(test)]
    pub(super) fn same_record_at(&self, index: usize, other: &Self, other_index: usize) -> bool {
        let (Some(left), Some(right)) = (self.get_record(index), other.get_record(other_index))
        else {
            return false;
        };
        std::ptr::eq(left, right)
    }

    /// Appends a step introduced by `owner`.
    pub(super) fn push(&mut self, step: Step, owner: usize) {
        let record = Arc::new(RecordedStep { step, owner });
        self.root = push_step_node(self.root.take(), record);
        self.len += 1;
    }

    /// Edits one step in place in this version while preserving earlier snapshots.
    pub(super) fn update_step(&mut self, index: usize, edit: impl FnOnce(&mut Step)) {
        assert!(index < self.len, "step index out of range");
        let mut edit = Some(edit);
        self.root = update_step_node(self.root.take(), index, &mut edit);
    }

    /// Iterates over the steps in sequence order.
    #[cfg(test)]
    pub(super) fn iter(&self) -> PersistentStepsIter<'_> {
        let mut iter = PersistentStepsIter { stack: Vec::new() };
        if let Some(root) = self.root.as_deref() {
            iter.stack.push(StepIterItem::Node(root));
        }
        iter
    }

    /// Finds the last index whose step matches `predicate`.
    pub(super) fn rposition(&self, mut predicate: impl FnMut(&Step) -> bool) -> Option<usize> {
        rposition_step_node(self.root.as_deref(), 0, &mut predicate)
    }

    #[cfg(test)]
    fn height(&self) -> u16 {
        step_node_height(self.root.as_deref())
    }
}

fn step_node_len(node: Option<&StepNode>) -> usize {
    node.map_or(0, step_node_item_len)
}

const fn step_node_item_len(node: &StepNode) -> usize {
    match node {
        StepNode::Leaf(items) => items.len(),
        StepNode::Branch { len, .. } => *len,
    }
}

fn step_node_height(node: Option<&StepNode>) -> u16 {
    node.map_or(0, step_node_item_height)
}

const fn step_node_item_height(node: &StepNode) -> u16 {
    match node {
        StepNode::Leaf(_) => 1,
        StepNode::Branch { height, .. } => *height,
    }
}

fn make_step_branch(
    left: Option<Arc<StepNode>>,
    right: Option<Arc<StepNode>>,
) -> Option<Arc<StepNode>> {
    match (left, right) {
        (None, right) => right,
        (left, None) => left,
        (Some(left), Some(right)) => {
            let len = step_node_item_len(&left) + step_node_item_len(&right);
            let height = 1 + step_node_item_height(&left).max(step_node_item_height(&right));
            Some(Arc::new(StepNode::Branch {
                left: Some(left),
                right: Some(right),
                len,
                height,
            }))
        }
    }
}

fn balance_step_children(
    left: Option<Arc<StepNode>>,
    right: Option<Arc<StepNode>>,
) -> Option<Arc<StepNode>> {
    let left_height = step_node_height(left.as_deref());
    let right_height = step_node_height(right.as_deref());
    if left_height > right_height + 1 {
        let Some(left_node) = left else {
            return right;
        };
        let StepNode::Branch {
            left: left_left,
            right: left_right,
            ..
        } = left_node.as_ref()
        else {
            return make_step_branch(Some(left_node), right);
        };
        if step_node_height(left_left.as_deref()) >= step_node_height(left_right.as_deref()) {
            let new_right = make_step_branch(left_right.clone(), right);
            return make_step_branch(left_left.clone(), new_right);
        }
        let Some(left_right_node) = left_right else {
            return make_step_branch(Some(left_node), right);
        };
        let StepNode::Branch {
            left: pivot_left,
            right: pivot_right,
            ..
        } = left_right_node.as_ref()
        else {
            return make_step_branch(Some(left_node), right);
        };
        let new_left = make_step_branch(left_left.clone(), pivot_left.clone());
        let new_right = make_step_branch(pivot_right.clone(), right);
        return make_step_branch(new_left, new_right);
    }
    if right_height > left_height + 1 {
        let Some(right_node) = right else {
            return left;
        };
        let StepNode::Branch {
            left: right_left,
            right: right_right,
            ..
        } = right_node.as_ref()
        else {
            return make_step_branch(left, Some(right_node));
        };
        if step_node_height(right_right.as_deref()) >= step_node_height(right_left.as_deref()) {
            let new_left = make_step_branch(left, right_left.clone());
            return make_step_branch(new_left, right_right.clone());
        }
        let Some(right_left_node) = right_left else {
            return make_step_branch(left, Some(right_node));
        };
        let StepNode::Branch {
            left: pivot_left,
            right: pivot_right,
            ..
        } = right_left_node.as_ref()
        else {
            return make_step_branch(left, Some(right_node));
        };
        let new_left = make_step_branch(left, pivot_left.clone());
        let new_right = make_step_branch(pivot_right.clone(), right_right.clone());
        return make_step_branch(new_left, new_right);
    }
    make_step_branch(left, right)
}

fn push_step_node(node: Option<Arc<StepNode>>, record: Arc<RecordedStep>) -> Option<Arc<StepNode>> {
    let Some(node) = node else {
        return Some(Arc::new(StepNode::Leaf(vec![record])));
    };
    match node.as_ref() {
        StepNode::Leaf(items) if items.len() < STEP_LEAF_CAPACITY => {
            let mut items = items.clone();
            items.push(record);
            Some(Arc::new(StepNode::Leaf(items)))
        }
        StepNode::Leaf(_) => {
            let leaf = Arc::new(StepNode::Leaf(vec![record]));
            make_step_branch(Some(node), Some(leaf))
        }
        StepNode::Branch { left, right, .. } => {
            let new_right = push_step_node(right.clone(), record);
            balance_step_children(left.clone(), new_right)
        }
    }
}

fn update_step_node<F: FnOnce(&mut Step)>(
    node: Option<Arc<StepNode>>,
    index: usize,
    edit: &mut Option<F>,
) -> Option<Arc<StepNode>> {
    let mut node = node?;
    match Arc::make_mut(&mut node) {
        StepNode::Leaf(items) => {
            let record = Arc::make_mut(&mut items[index]);
            edit.take().expect("step edit called once")(&mut record.step);
        }
        StepNode::Branch { left, right, .. } => {
            let left_len = step_node_len(left.as_deref());
            if index < left_len {
                *left = update_step_node(left.take(), index, edit);
            } else {
                *right = update_step_node(right.take(), index - left_len, edit);
            }
        }
    }
    Some(node)
}

fn get_step_node(node: Option<&StepNode>, index: usize) -> Option<&RecordedStep> {
    let mut node = node;
    let mut index = index;
    loop {
        match node? {
            StepNode::Leaf(items) => return items.get(index).map(Arc::as_ref),
            StepNode::Branch { left, right, .. } => {
                let left_len = step_node_len(left.as_deref());
                if index < left_len {
                    node = left.as_deref();
                } else {
                    index -= left_len;
                    node = right.as_deref();
                }
            }
        }
    }
}

fn rposition_step_node(
    node: Option<&StepNode>,
    base: usize,
    predicate: &mut dyn FnMut(&Step) -> bool,
) -> Option<usize> {
    match node? {
        StepNode::Leaf(items) => items
            .iter()
            .enumerate()
            .rev()
            .find_map(|(offset, record)| predicate(&record.step).then_some(base + offset)),
        StepNode::Branch { left, right, .. } => {
            let left_len = step_node_len(left.as_deref());
            rposition_step_node(right.as_deref(), base + left_len, predicate)
                .or_else(|| rposition_step_node(left.as_deref(), base, predicate))
        }
    }
}

#[cfg(test)]
enum StepIterItem<'a> {
    Node(&'a StepNode),
    Step(&'a Step),
}

/// In-order iterator over a [`PersistentSteps`] sequence.
#[cfg(test)]
pub(super) struct PersistentStepsIter<'a> {
    stack: Vec<StepIterItem<'a>>,
}

#[cfg(test)]
impl<'a> Iterator for PersistentStepsIter<'a> {
    type Item = &'a Step;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            match self.stack.pop()? {
                StepIterItem::Node(StepNode::Leaf(items)) => {
                    for record in items.iter().rev() {
                        self.stack.push(StepIterItem::Step(&record.step));
                    }
                }
                StepIterItem::Node(StepNode::Branch { left, right, .. }) => {
                    if let Some(right) = right {
                        self.stack.push(StepIterItem::Node(right));
                    }
                    if let Some(left) = left {
                        self.stack.push(StepIterItem::Node(left));
                    }
                }
                StepIterItem::Step(step) => return Some(step),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistent_map_snapshots_are_independent_and_balanced() {
        let mut map = PersistentMap::default();
        for key in (0..1_000).rev() {
            map.insert(key, key * 2);
        }
        assert_eq!(map.len(), 1_000);
        assert!(map.height() <= 11);

        let snapshot = map.clone();
        for key in 0..1_000 {
            map.insert(key, key * 3);
        }
        for key in 0..1_000 {
            assert_eq!(map.get(&key), Some(&(key * 3)));
            assert_eq!(snapshot.get(&key), Some(&(key * 2)));
        }
    }

    #[test]
    fn persistent_map_balances_sorted_string_keys() {
        let mut map = PersistentMap::default();
        for index in 0..16_000 {
            map.insert(format!("e{index}"), index);
        }
        assert_eq!(map.len(), 16_000);
        assert!(map.height() <= 20, "height was {}", map.height());
        for index in (0..16_000).step_by(97) {
            assert_eq!(map.get(&format!("e{index}")), Some(&index));
        }
    }

    #[test]
    fn persistent_map_matches_ordered_map_across_snapshots() {
        let mut map = PersistentMap::default();
        let mut expected = std::collections::BTreeMap::new();
        let mut snapshots = Vec::new();
        let mut state = 0x1234_5678_9abc_def0_u64;
        for operation in 0..20_000_u64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let key = (state >> 32) % 3_000;
            let value = usize::try_from(operation).expect("operation count fits usize");
            map.insert(key, value);
            expected.insert(key, value);
            if operation % 2_500 == 0 {
                snapshots.push((map.clone(), expected.clone()));
            }
        }
        for (snapshot, snapshot_expected) in snapshots {
            for key in 0..3_000 {
                assert_eq!(snapshot.get(&key), snapshot_expected.get(&key));
            }
        }
        for key in 0..3_000 {
            assert_eq!(map.get(&key), expected.get(&key));
        }
    }

    #[test]
    fn persistent_steps_share_prefixes_and_keep_snapshots() {
        let mut steps = PersistentSteps::default();
        for index in 0..200 {
            steps.push(Step::builder().source("agent").build(), 0);
            steps.update_step(index, |step| {
                step.content
                    .push(super::super::wire::ContentPart::text(format!(
                        "step-{index}"
                    )));
            });
        }
        let snapshot = steps.clone();
        steps.update_step(100, |step| {
            step.content[0].text = Some("changed".into());
        });
        steps.push(Step::builder().source("agent").build(), 1);

        assert_eq!(snapshot.len(), 200);
        assert_eq!(steps.len(), 201);
        assert_eq!(
            snapshot.get(100).unwrap().content[0].text.as_deref(),
            Some("step-100")
        );
        assert_eq!(
            steps.get(100).unwrap().content[0].text.as_deref(),
            Some("changed")
        );
        let texts: Vec<_> = steps
            .iter()
            .map(|step| {
                step.content
                    .first()
                    .and_then(|part| part.text.as_deref())
                    .unwrap_or("")
            })
            .collect();
        assert_eq!(texts.len(), 201);
        assert_eq!(texts[0], "step-0");
        assert_eq!(texts[199], "step-199");
        assert_eq!(texts[200], "");
        assert!(steps.same_record_at(0, &snapshot, 0));
        assert!(!steps.same_record_at(100, &snapshot, 100));
    }

    #[test]
    fn persistent_steps_stay_balanced_and_search_from_the_end() {
        let mut steps = PersistentSteps::default();
        for index in 0..5_000 {
            let source = if index % 100 == 0 { "user" } else { "agent" };
            steps.push(Step::builder().source(source).build(), 0);
        }

        assert!(steps.height() <= 18, "height was {}", steps.height());
        assert_eq!(steps.rposition(|step| step.source == "agent"), Some(4_999));
        assert_eq!(steps.rposition(|step| step.source == "user"), Some(4_900));
        assert_eq!(steps.rposition(|_| false), None);
    }

    #[test]
    fn persistent_steps_update_unique_records_in_place() {
        let mut steps = PersistentSteps::default();
        for _ in 0..80 {
            steps.push(Step::builder().source("agent").build(), 0);
        }

        let before = std::ptr::from_ref(steps.get_record(47).unwrap());
        steps.update_step(47, |step| step.source = "user".into());
        let after = std::ptr::from_ref(steps.get_record(47).unwrap());
        assert!(std::ptr::eq(before, after));
        assert_eq!(steps.get(47).unwrap().source, "user");
    }
}
