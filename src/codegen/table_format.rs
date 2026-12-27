//! Shared internal formatting helpers for 7-column codegen ASCII report tables.

use std::fmt::{Display, Write as _};

pub(super) fn format_scaled_ns(ns: f64) -> String {
    if ns >= 1e9 {
        format!("{:.2} s", ns / 1e9)
    } else if ns >= 1e6 {
        format!("{:.2} ms", ns / 1e6)
    } else if ns >= 1e3 {
        format!("{:.2} us", ns / 1e3)
    } else {
        format!("{ns:.2} ns")
    }
}

pub(super) fn format_result_cell(result_name: &str) -> String {
    if result_name == "()" || result_name.is_empty() {
        "()".to_string()
    } else if result_name.starts_with('%') {
        result_name.to_string()
    } else {
        format!("%{result_name}")
    }
}

fn write_seven_col_row<T: Display>(out: &mut String, cols: &[T; 7], widths: &[usize; 7]) {
    let [c0, c1, c2, c3, c4, c5, c6] = cols;
    let [w0, w1, w2, w3, w4, w5, w6] = *widths;
    let _ = writeln!(
        out,
        "{c0:<w0$}  {c1:<w1$}  {c2:>w2$}  {c3:>w3$}  {c4:>w4$}  {c5:>w5$}  {c6:>w6$}",
    );
}

pub(super) fn write_seven_col_table(
    out: &mut String,
    headers: [&str; 7],
    rows: &[[String; 7]],
    empty_message: &str,
) {
    let mut widths = headers.map(str::len);
    for row in rows {
        for (width, cell) in widths.iter_mut().zip(row.iter()) {
            *width = (*width).max(cell.len());
        }
    }
    let divider_width = widths.iter().sum::<usize>() + (widths.len() - 1) * 2;
    let divider = "-".repeat(divider_width);

    write_seven_col_row(out, &headers, &widths);
    let _ = writeln!(out, "{divider}");
    if rows.is_empty() {
        let _ = writeln!(out, "{empty_message}");
    } else {
        for row in rows {
            write_seven_col_row(out, row, &widths);
        }
    }
    let _ = writeln!(out, "{divider}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_scaled_ns_boundaries() {
        assert_eq!(format_scaled_ns(0.0), "0.00 ns");
        assert_eq!(format_scaled_ns(999.99), "999.99 ns");
        assert_eq!(format_scaled_ns(1_000.0), "1.00 us");
        assert_eq!(format_scaled_ns(999_999.0), "1000.00 us");
        assert_eq!(format_scaled_ns(1_000_000.0), "1.00 ms");
        assert_eq!(format_scaled_ns(999_999_999.0), "1000.00 ms");
        assert_eq!(format_scaled_ns(1_000_000_000.0), "1.00 s");
        assert_eq!(format_scaled_ns(2_500_000_000.0), "2.50 s");
    }

    #[test]
    fn test_format_result_cell_variants() {
        assert_eq!(format_result_cell(""), "()");
        assert_eq!(format_result_cell("()"), "()");
        assert_eq!(format_result_cell("%0"), "%0");
        assert_eq!(format_result_cell("%hidden"), "%hidden");
        assert_eq!(format_result_cell("0"), "%0");
        assert_eq!(format_result_cell("hidden"), "%hidden");
    }

    #[test]
    fn test_write_seven_col_table_populated() {
        let headers = ["Result", "Op", "C2", "C3", "C4", "C5", "C6"];
        let rows = [[
            "%out",
            "stablehlo.add",
            "10",
            "120.00 ns",
            "150.00 ns",
            "1.50 us",
            "100.0%",
        ]
        .map(str::to_string)];
        let mut out = String::new();
        write_seven_col_table(&mut out, headers, &rows, "(empty)");
        let expected = concat!(
            "Result  Op             C2         C3         C4       C5      C6\n",
            "----------------------------------------------------------------\n",
            "%out    stablehlo.add  10  120.00 ns  150.00 ns  1.50 us  100.0%\n",
            "----------------------------------------------------------------\n",
        );
        assert_eq!(out, expected);
    }

    #[test]
    fn test_write_seven_col_table_empty() {
        let headers = ["Result", "Op", "Calls", "Min", "Avg", "Total", "Share"];
        let mut out = String::new();
        write_seven_col_table(&mut out, headers, &[], "(no rows)");
        let expected = concat!(
            "Result  Op  Calls  Min  Avg  Total  Share\n",
            "-----------------------------------------\n",
            "(no rows)\n",
            "-----------------------------------------\n",
        );
        assert_eq!(out, expected);
    }
}
