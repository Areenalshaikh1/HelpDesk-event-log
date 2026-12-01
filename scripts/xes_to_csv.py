"""Convert the A1 prepared XES log to events.csv (case, activity, resource, timestamp, @@index)."""
import sys, csv
import xml.etree.ElementTree as ET

src, dst = sys.argv[1], sys.argv[2]
NS = "{http://www.xes-standard.org/}"
rows = []
for _, el in ET.iterparse(src, events=("end",)):
    if el.tag == NS + "trace":
        case = None
        for a in el:
            if a.tag == NS + "string" and a.get("key") == "concept:name":
                case = a.get("value")
        for ev in el.findall(NS + "event"):
            d = {c.get("key"): c.get("value") for c in ev}
            rows.append((case, d.get("concept:name"), d.get("Resource"), d.get("time:timestamp"), d.get("@@index")))
        el.clear()
with open(dst, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "activity", "resource", "timestamp", "idx"])
    w.writerows(rows)
print(len(rows), "events,", len({r[0] for r in rows}), "cases")
