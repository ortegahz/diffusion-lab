#!/usr/bin/env bash
# diffusion-lab 工程专属 skill 部署脚本（唯一编辑源 skills/ -> 双根部署）
#
# 用法:
#   bash skills/install_project_skills.sh           # 部署（只新增；目标已存在且内容不同 ⇒ 跳过 + 警告，绝不覆盖）
#   bash skills/install_project_skills.sh --check   # 只比对不改；任何不一致 ⇒ 退出码 1
#   bash skills/install_project_skills.sh --help
#
# 部署根（只有这两个；不碰 ~/.agents / ~/.minimax / 其他 skill 目录）:
#   $REPO_ROOT/.codex/skills
#   ${CODEX_HOME:-$HOME/.codex}/skills
#
# 退出码: 0 全绿 / 1 有不一致或未能部署 / 2 用法错误
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_ROOT="$REPO_ROOT/skills"
REPO_SKILLS="$REPO_ROOT/.codex/skills"
CODEX_SKILLS="${CODEX_HOME:-$HOME/.codex}/skills"

# 白名单：只含 diffusion-lab 的 3 个工程专用 skill
SKILLS=(diffusion-data-curator sampler-gatekeeper sd35-runner)

MODE=sync
case "${1:-}" in
  --check) MODE=check ;;
  "")      ;;
  -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
  *) echo "用法: bash $0 [--check]" >&2; exit 2 ;;
esac

md5of() { md5sum "$1" | cut -d' ' -f1; }

list_files() {
  local d="$1"
  [ -d "$d" ] || return 0
  ( cd "$d" && find . -type f \
      -not -path '*/__pycache__/*' -not -name '*.pyc' -not -name '*.bak_*' \
      | sed 's|^\./||' | sort )
}

same_tree() {
  local src="$1" dst="$2"
  [ -d "$dst" ] || return 1
  [ "$(list_files "$src")" = "$(list_files "$dst")" ] || return 1
  local rel
  while IFS= read -r rel; do
    [ -n "$rel" ] || continue
    [ "$(md5of "$src/$rel")" = "$(md5of "$dst/$rel")" ] || return 1
  done < <(list_files "$src")
  return 0
}

fail=0

echo "== install_project_skills (diffusion-lab) =="
echo "源        : $SRC_ROOT"
echo "模式      : $MODE"
echo "白名单    : ${SKILLS[*]}"
echo

roots=("$REPO_SKILLS" "$CODEX_SKILLS")

for root in "${roots[@]}"; do
  echo "-- 目标根 $root"
  for name in "${SKILLS[@]}"; do
    src="$SRC_ROOT/$name"
    dst="$root/$name"
    echo "  [$name]"

    if [ ! -f "$src/SKILL.md" ]; then
      echo "    FAIL 源缺失: $src/SKILL.md"
      fail=1
      continue
    fi

    if [ "$MODE" = sync ]; then
      if [ -e "$dst" ]; then
        if same_tree "$src" "$dst"; then
          echo "    已存在且一致（无需改动）: $dst"
        else
          echo "    WARN 目标已存在且内容不同 → 跳过并保留原内容（绝不覆盖）: $dst"
          fail=1
          continue
        fi
      else
        mkdir -p "$dst" || { echo "    FAIL 无法创建: $dst"; fail=1; continue; }
        while IFS= read -r rel; do
          [ -n "$rel" ] || continue
          mkdir -p "$(dirname "$dst/$rel")"
          cp -p "$src/$rel" "$dst/$rel" || { echo "    FAIL 复制失败: $rel"; fail=1; }
        done < <(list_files "$src")
      fi
    fi

    # 逐文件 md5（sync = 安装后验证；check = 只读比对）
    while IFS= read -r rel; do
      [ -n "$rel" ] || continue
      s_md5="$(md5of "$src/$rel")"
      if [ ! -f "$dst/$rel" ]; then
        printf '    MISMATCH %-32s src=%s dst=<缺失>\n' "$rel" "$s_md5"
        fail=1
        continue
      fi
      d_md5="$(md5of "$dst/$rel")"
      if [ "$s_md5" = "$d_md5" ]; then
        printf '    OK       %-32s src=%s dst=%s\n' "$rel" "$s_md5" "$d_md5"
      else
        printf '    MISMATCH %-32s src=%s dst=%s\n' "$rel" "$s_md5" "$d_md5"
        fail=1
      fi
    done < <(list_files "$src")

    # 目标目录有源里没有的文件也算不一致
    if [ -d "$dst" ] && [ "$(list_files "$dst")" != "$(list_files "$src")" ]; then
      echo "    MISMATCH 目标目录文件集合与源不同: $dst"
      fail=1
    fi
  done
  echo
done

echo
if [ "$fail" -ne 0 ]; then
  echo "❌ 存在不一致或未能部署（mode=$MODE）"
  exit 1
fi
echo "✅ diffusion-lab 工程专用 skill 全部 md5 一致（mode=$MODE）"

