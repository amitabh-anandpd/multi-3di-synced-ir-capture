#!/bin/bash
# Copy raw session folders to the Drive archive and verify each one, surviving network drops.
#   bash tools/archive_verify.sh logs/p04_archive_list.txt "gdrive:3d fist reconstruction/raw_archive/P04" logs/archive_P04_verify.log
# Per folder: wait until the Drive API resolves, rclone copy, rclone check --one-way; retry up to 6 times.
# Prints "ALL VERIFIED (n folders)" only when every folder's check passed; never deletes anything.
LIST="$1"; DEST="$2"; LOG="$3"
: > "$LOG"
online() { timeout 20 rclone lsd "${DEST%%:*}:" --max-depth 1 > /dev/null 2>&1; }
ok=0; bad=()
while read -r s; do
  [ -z "$s" ] && continue
  done_=0
  for try in 1 2 3 4 5 6; do
    until online; do sleep 60; done
    echo "== $s try $try $(date +%T)" >> "$LOG"
    rclone copy "sessions/$s" "$DEST/$s" --transfers 4 --retries 5 --low-level-retries 20 >> "$LOG" 2>&1
    if rclone check "sessions/$s" "$DEST/$s" --one-way >> "$LOG" 2>&1; then
      echo "VERIFIED $s" >> "$LOG"; done_=1; break
    fi
  done
  if [ $done_ = 1 ]; then ok=$((ok+1)); else bad+=("$s"); echo "GAVE UP $s" >> "$LOG"; fi
done < "$LIST"
if [ ${#bad[@]} = 0 ]; then echo "ALL VERIFIED ($ok folders)"; else echo "$ok verified, NOT verified: ${bad[*]}"; fi
