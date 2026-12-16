interface DataTableProps {
  rows: Record<string, unknown>[];
  columns?: string[];
  maxRows?: number;
  emptyText?: string;
}

function formatCell(val: unknown): string {
  if (val === null || val === undefined) return "—";
  if (typeof val === "number") {
    if (Number.isInteger(val)) return val.toLocaleString();
    return Math.abs(val) < 0.001 && val !== 0 ? val.toExponential(2) : val.toFixed(4);
  }
  if (typeof val === "boolean") return val ? "Yes" : "No";
  return String(val);
}

export default function DataTable({
  rows,
  columns,
  maxRows = 100,
  emptyText = "No records available.",
}: DataTableProps) {
  if (!rows || rows.length === 0) {
    return (
      <div className="rounded-xl border border-sky-100 bg-sky-50/50 p-4 text-sm text-slate-500">
        {emptyText}
      </div>
    );
  }

  const cols = columns && columns.length > 0 ? columns : Object.keys(rows[0]);
  const visible = rows.slice(0, maxRows);

  return (
    <div className="overflow-x-auto rounded-2xl border border-sky-100 bg-white shadow-sm dark:border-sky-400/20 dark:bg-navy-900">
      <table className="min-w-full divide-y divide-sky-100 text-left text-xs sm:text-sm dark:divide-sky-400/15">
        <thead className="bg-gradient-to-r from-sky-50 to-blue-50 text-slate-700 dark:from-navy-800 dark:to-blue-950 dark:text-sky-200">
          <tr>
            {cols.map((col) => (
              <th key={col} className="whitespace-nowrap px-4 py-3 font-semibold">
                {col}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
          {visible.map((row, idx) => (
            <tr key={idx} className="hover:bg-sky-50/40 dark:hover:bg-sky-900/20 transition-colors">
              {cols.map((col) => (
                <td key={col} className="whitespace-nowrap px-4 py-2.5 text-slate-700 dark:text-slate-300">
                  {formatCell(row[col])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length > maxRows && (
        <div className="border-t border-sky-100 bg-sky-50/40 px-4 py-2 text-xs text-slate-500">
          Showing {maxRows} of {rows.length} rows
        </div>
      )}
    </div>
  );
}
