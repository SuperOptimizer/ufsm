#!/bin/bash
# ufsm get URL OUT (2026-11-28, src/get.c: downloads without curl, the hostfs image): over a local range-serving HTTP root, a 70 MB object
# (two 64 MB ranges) arrives byte for byte, as 2 ranged GETs; a small one in one; a missing one is status 1 with no OUT / OUT.part left;
# a local path is a copy; no name after the last '/' is a usage error (2).
set -u
U=${1:?ufsm binary}; U=$(readlink -f "$U")
D=$(mktemp -d /tmp/test_get_XXXXXX); SRV=
fail() { echo "test_get: FAIL: $*" >&2; [ -n "$SRV" ] && kill $SRV 2> /dev/null; echo "(kept $D)" >&2; exit 1; }
mkdir -p "$D/s/d"
head -c 73400320 /dev/urandom > "$D/s/d/big.bin"; printf 'hello\n' > "$D/s/small.txt"
python3 -I - "$D/s" "$D/port" "$D/req.log" <<'EOF' &
import http.server, os, re, sys
root, portf, reqf = sys.argv[1], sys.argv[2], sys.argv[3]
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_HEAD(self): self.serve(False)
    def do_GET(self): self.serve(True)
    def serve(self, body):
        with open(reqf, "a") as f: f.write(self.path + " " + str(self.headers.get("Range")) + "\n")
        p = os.path.normpath(os.path.join(root, self.path.lstrip("/")))
        if not p.startswith(root) or not os.path.isfile(p):
            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
        n = os.path.getsize(p); r = self.headers.get("Range"); lo, hi, code = 0, n - 1, 200
        if r:
            m = re.match(r"bytes=(\d*)-(\d*)$", r.strip())
            if m.group(1) == "": lo = max(0, n - int(m.group(2)))
            else:
                lo = int(m.group(1)); hi = min(n - 1, int(m.group(2))) if m.group(2) else n - 1
            code = 206
        self.send_response(code); self.send_header("Content-Length", str(hi - lo + 1)); self.send_header("Accept-Ranges", "bytes")
        if code == 206: self.send_header("Content-Range", f"bytes {lo}-{hi}/{n}")
        self.end_headers()
        if body:
            with open(p, "rb") as f: f.seek(lo); self.wfile.write(f.read(hi - lo + 1))
s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
open(portf + ".tmp", "w").write(str(s.server_address[1])); os.rename(portf + ".tmp", portf)
s.serve_forever()
EOF
SRV=$!
for _ in $(seq 100); do [ -s "$D/port" ] && break; sleep 0.1; done
[ -s "$D/port" ] || fail "the HTTP server did not start"
H="http://127.0.0.1:$(cat "$D/port")"
"$U" get "$H/d/big.bin" "$D/big" > "$D/g1.log" 2>&1 || fail "get big ($D/g1.log)"
cmp -s "$D/big" "$D/s/d/big.bin" || fail "the big object differs"
nr=$(grep -c '^/d/big.bin bytes=' "$D/req.log"); [ "$nr" = 2 ] || fail "$nr ranged GETs of the big object, want 2: $(tr '\n' ' ' < "$D/req.log")"
"$U" get "$H/small.txt" "$D/small" --quiet 1 > "$D/g2.log" 2>&1 || fail "get small ($D/g2.log)"
cmp -s "$D/small" "$D/s/small.txt" || fail "the small object differs"
"$U" get "$H/d/nope.bin" "$D/nope" > "$D/g3.log" 2>&1; rc=$?
[ $rc = 1 ] || fail "a missing object: status $rc, want 1"
[ ! -e "$D/nope" ] && [ ! -e "$D/nope.part" ] || fail "a missing object left a file"
"$U" get "$D/s/small.txt" "$D/local" --quiet 1 > /dev/null 2>&1 && cmp -s "$D/local" "$D/s/small.txt" || fail "a local path"
"$U" get "$H/" "$D/x" > /dev/null 2>&1; rc=$?; [ $rc = 2 ] || fail "no object name: status $rc, want 2"
kill $SRV 2> /dev/null
rm -rf "$D"; echo "test_get: ok (70 MB in 2 ranges, small, missing = 1, local copy, usage = 2)"
