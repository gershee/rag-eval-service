#!/usr/bin/env bash
set -euo pipefail

mkdir -p results

OS_NAME="$(uname -s)"
ARCH="$(uname -m)"
TIMESTAMP_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"

if [ "${OS_NAME}" = "Darwin" ]; then
  MACOS_VER="$(sw_vers -productName) $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
  CPU_MODEL="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'unknown')"
  PHYS_CORES="$(sysctl -n hw.physicalcpu 2>/dev/null || echo 'unknown')"
  LOGICAL_CORES="$(sysctl -n hw.logicalcpu 2>/dev/null || echo 'unknown')"
  MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
  RAM_GB="$(awk "BEGIN {printf \"%.2f GiB\", ${MEM_BYTES} / 1073741824}")"
else
  MACOS_VER="${OS_NAME} $(uname -r)"
  CPU_MODEL="$(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo 2>/dev/null | xargs || echo 'unknown')"
  PHYS_CORES="$(nproc 2>/dev/null || echo 'unknown')"
  LOGICAL_CORES="${PHYS_CORES}"
  RAM_GB="$(awk '/MemTotal/{printf "%.2f GiB", $2 / 1048576}' /proc/meminfo 2>/dev/null || echo 'unknown')"
fi

DOCKER_VER="$(docker --version 2>/dev/null || echo 'docker unavailable')"
if DOCKER_CPUS="$(docker info --format '{{.NCPU}}' 2>/dev/null)" && [ -n "${DOCKER_CPUS}" ] && [ "${DOCKER_CPUS}" != "0" ]; then
  DOCKER_MEM_BYTES="$(docker info --format '{{.MemTotal}}' 2>/dev/null || echo '0')"
  if [ "${DOCKER_MEM_BYTES}" != "0" ] && [ -n "${DOCKER_MEM_BYTES}" ]; then
    DOCKER_MEM="$(awk "BEGIN {printf \"%.2f GiB\", ${DOCKER_MEM_BYTES} / 1073741824}")"
  else
    DOCKER_MEM="unknown"
  fi
else
  DOCKER_CPUS="unreachable"
  DOCKER_MEM="unreachable"
fi

COLIMA_INFO="not detected"
if command -v colima >/dev/null 2>&1; then
  if COLIMA_RAW="$(colima status 2>&1)"; then
    COLIMA_INFO="$(echo "${COLIMA_RAW}" | sed -n 's/.*msg="\(.*\)".*/\1/p' | grep -v 'socket:' | paste -sd ';' - | sed 's/;/; /g')"
  else
    COLIMA_INFO="not running or unreachable from current shell"
  fi
fi

cat > results/machine.md <<EOF
Captured automatically by \`scripts/machine_info.sh\` at \`${TIMESTAMP_UTC}\`:

| Property | Value |
| --- | --- |
| OS | ${MACOS_VER} (${ARCH}) |
| CPU | ${CPU_MODEL} |
| Host Cores | ${PHYS_CORES} physical / ${LOGICAL_CORES} logical |
| Host RAM | ${RAM_GB} |
| Docker CLI | ${DOCKER_VER} |
| Docker Engine / VM CPUs | ${DOCKER_CPUS} |
| Docker Engine / VM RAM | ${DOCKER_MEM} |
| Colima Status | ${COLIMA_INFO} |
EOF

echo "Wrote results/machine.md"
