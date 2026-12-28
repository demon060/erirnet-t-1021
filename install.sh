#!/usr/bin/env bash
# 用法: bash install.sh /path/to/NAFNet
set -e
DST="${1:?用法: bash install.sh /path/to/NAFNet}"
[ -d "$DST/basicsr/models/archs" ] || { echo "$DST 不像 NAFNet 仓库(缺少 basicsr/models/archs)"; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"
for d in basicsr scripts options deploy docs; do cp -r "$HERE/$d" "$DST/"; done
echo "已复制到 $DST"
