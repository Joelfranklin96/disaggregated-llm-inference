#!/usr/bin/env bash
# Live Prometheus + Grafana (local Docker) for a running topology, using vLLM's own dashboard
# fetched at the pinned release.
#   scripts/dashboards.sh up configs/topologies/mock_1p1d.yaml   # http://localhost:3000
#   scripts/dashboards.sh down
# For engines on a GPU pod, forward their ports first and use the pod's topology file, e.g.
#   ssh -N -L 8100:127.0.0.1:8100 -L 8200:127.0.0.1:8200 root@IP -p PORT -i KEY
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../configs/versions.env
source "$ROOT/configs/versions.env"
export OBS_DIR="$ROOT/runs/observability" PROMETHEUS_IMAGE GRAFANA_IMAGE
compose=(docker compose -p pdcluster-obs -f "$ROOT/configs/observability/docker-compose.yaml")

case "${1:-}" in
    up)
        topo="${2:?usage: $0 up TOPOLOGY}"
        mkdir -p "$OBS_DIR/dashboards"
        python3 -m pdcluster.metrics prometheus-config "$topo" >"$OBS_DIR/prometheus.yaml"
        # The dashboard names its datasource as an import-time input; provisioning needs a uid.
        curl -fsSL "$VLLM_GRAFANA_DASHBOARD_URL" \
            | sed 's/\${DS_PROMETHEUS}/prometheus/g' >"$OBS_DIR/dashboards/vllm.json"
        "${compose[@]}" up -d --force-recreate
        echo "Grafana:    http://localhost:3000 (dashboard \"vLLM\")"
        echo "Prometheus: http://localhost:9090/targets"
        ;;
    down)
        "${compose[@]}" down
        ;;
    *)
        echo "usage: $0 up TOPOLOGY | down" >&2
        exit 2
        ;;
esac
