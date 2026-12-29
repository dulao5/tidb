// Copyright 2026 PingCAP, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! tidb-one per-table stale read (`tidb_one_stale_read_tables`,
//! `tidb_one_stale_read_ms`).
//!
//! In an autocommit, non-locking SELECT, the table readers of the listed
//! tables (rarely updated ones, e.g. game master data) read at
//! `statement read ts - tidb_one_stale_read_ms` from the closest replica as a
//! stale read, so a join can read them locally without asking the leader,
//! while the other tables of the same statement keep the normal read.

use std::collections::HashSet;
use std::sync::Arc;

use tidb_vardef::defaults::DEF_TIDB_ONE_STALE_READ_MS;

/// The parsed `tidb_one_stale_read_tables`: comma separated table names,
/// each either `table` (any database) or `db.table`, compared
/// case-insensitively.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OneStaleReadTables {
    /// Lowercased unqualified names.
    tables: HashSet<String>,
    /// Lowercased `(db, table)` names.
    qualified: HashSet<(String, String)>,
}

impl OneStaleReadTables {
    /// Parses the variable's value; `None` when it names no table.
    #[must_use]
    pub fn parse(value: &str) -> Option<Arc<Self>> {
        let mut parsed = Self::default();
        for name in value.split(',') {
            let name = name.trim().to_lowercase();
            if name.is_empty() {
                continue;
            }
            match name.split_once('.') {
                Some((db, table)) => {
                    let (db, table) = (db.trim(), table.trim());
                    if !db.is_empty() && !table.is_empty() {
                        parsed.qualified.insert((db.to_owned(), table.to_owned()));
                    }
                }
                None => {
                    parsed.tables.insert(name);
                }
            }
        }
        (!parsed.tables.is_empty() || !parsed.qualified.is_empty()).then(|| Arc::new(parsed))
    }

    /// Whether a qualified entry needs the database name to match.
    #[must_use]
    pub fn has_qualified(&self) -> bool {
        !self.qualified.is_empty()
    }

    /// Whether `table` of database `db` is listed. `table_l` is the
    /// lowercased table name; `db` (any case) is only read for a qualified
    /// entry and may be `None` when unknown.
    #[must_use]
    pub fn contains(&self, db: Option<&str>, table_l: &str) -> bool {
        if self.tables.contains(table_l) {
            return true;
        }
        match db {
            Some(db) if self.has_qualified() => self
                .qualified
                .contains(&(db.to_lowercase(), table_l.to_owned())),
            _ => false,
        }
    }
}

/// What a statement's table readers need: the listed tables and the
/// staleness. Present on a statement only while the session lists a table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OneStaleRead {
    /// `tidb_one_stale_read_tables`.
    pub tables: Arc<OneStaleReadTables>,
    /// `tidb_one_stale_read_ms`.
    pub ms: u64,
}

impl OneStaleRead {
    /// Go `applyOneStaleRead`'s timestamp: `start_ts`'s physical time moved
    /// back by `ms`, with a zero logical part; `None` when the read has no
    /// timestamp or the result would not be positive.
    #[must_use]
    pub fn stale_start_ts(&self, start_ts: u64) -> Option<u64> {
        stale_start_ts(start_ts, self.ms)
    }
}

/// See [`OneStaleRead::stale_start_ts`].
#[must_use]
pub fn stale_start_ts(start_ts: u64, ms: u64) -> Option<u64> {
    const PHYSICAL_SHIFT_BITS: u32 = 18;
    if ms == 0 || start_ts == 0 {
        return None;
    }
    let physical = (start_ts >> PHYSICAL_SHIFT_BITS)
        .checked_sub(ms)
        .filter(|physical| *physical > 0)?;
    Some(physical << PHYSICAL_SHIFT_BITS)
}

/// The `tidb_one_stale_read_ms` value, Go `TidbOptInt64(val, 3000)`.
pub(crate) fn parse_stale_read_ms(value: &str) -> u64 {
    value
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|ms| *ms > 0)
        .unwrap_or(DEF_TIDB_ONE_STALE_READ_MS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_and_qualified_names() {
        assert_eq!(OneStaleReadTables::parse(""), None);
        assert_eq!(OneStaleReadTables::parse(" , ,"), None);
        assert_eq!(OneStaleReadTables::parse("db."), None);

        let tables = OneStaleReadTables::parse(" Items , game.Masters,,users ").unwrap();
        assert!(tables.contains(None, "items"));
        assert!(tables.contains(Some("any_db"), "items"));
        assert!(tables.contains(None, "users"));
        assert!(!tables.contains(None, "user_items"));
        assert!(tables.has_qualified());
        // A qualified name needs its database.
        assert!(!tables.contains(None, "masters"));
        assert!(!tables.contains(Some("other"), "masters"));
        assert!(tables.contains(Some("GAME"), "masters"));
    }

    #[test]
    fn stale_start_ts_moves_physical_time_back() {
        let physical = 1_766_000_000_000u64;
        let ts = (physical << 18) | 12;
        assert_eq!(stale_start_ts(ts, 3000), Some((physical - 3000) << 18));
        assert_eq!(stale_start_ts(ts, 0), None);
        assert_eq!(stale_start_ts(0, 3000), None);
        assert_eq!(stale_start_ts(3000 << 18, 3000), None);
        assert_eq!(stale_start_ts(ts, u64::MAX), None);
        let read = OneStaleRead {
            tables: OneStaleReadTables::parse("t").unwrap(),
            ms: 1,
        };
        assert_eq!(read.stale_start_ts(ts), Some((physical - 1) << 18));
    }

    #[test]
    fn parses_staleness() {
        assert_eq!(parse_stale_read_ms("1500"), 1500);
        assert_eq!(parse_stale_read_ms("0"), DEF_TIDB_ONE_STALE_READ_MS);
        assert_eq!(parse_stale_read_ms("x"), DEF_TIDB_ONE_STALE_READ_MS);
    }
}
