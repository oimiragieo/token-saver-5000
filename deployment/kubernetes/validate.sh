#!/bin/bash
#
# Check the manifests against the current Kubernetes context, and optionally apply them.
#
# Usage: IMAGE_DIGEST=sha256:... ./validate.sh [options]
#
# Options:
#   --dry-run          Check the manifests without changing the cluster (default)
#   --apply            Apply the manifests to the cluster
#   --skip-monitoring  Leave out the Prometheus Operator resources
#   --help             Show this help

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

DRY_RUN=true
NAMESPACE="token-saver-5000"
SKIP_MONITORING=false
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

while [[ $# -gt 0 ]]; do
  case $1 in
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    --apply)
      DRY_RUN=false
      shift
      ;;
    --skip-monitoring)
      SKIP_MONITORING=true
      shift
      ;;
    --help)
      sed -n '3,/^$/s/^# \{0,1\}//p' "$0"
      exit 0
      ;;
    *)
      echo -e "${RED}Unknown option: $1${NC}"
      exit 1
      ;;
  esac
done

print_section() {
  echo -e "\n${GREEN}$1${NC}"
}

print_info() {
  echo -e "  ${YELLOW}[INFO]${NC} $1"
}

print_success() {
  echo -e "  ${GREEN}[OK]${NC} $1"
}

print_error() {
  echo -e "  ${RED}[ERROR]${NC} $1"
}

check_command() {
  if ! command -v "$1" &> /dev/null; then
    print_error "$1 is not installed"
    return 1
  fi
  return 0
}

print_section "Checking prerequisites"

if ! check_command kubectl; then
  exit 1
fi
print_success "kubectl is installed"

if ! kubectl cluster-info &> /dev/null; then
  print_error "kubectl cannot reach the cluster. Check your kubeconfig."
  exit 1
fi
print_success "kubectl can reach the cluster $(kubectl config current-context)"

if ! $SKIP_MONITORING; then
  if kubectl get crd servicemonitors.monitoring.coreos.com &> /dev/null; then
    print_success "Prometheus Operator is installed"
  else
    print_info "Prometheus Operator is not installed. Monitoring resources are skipped."
    SKIP_MONITORING=true
  fi
fi

DEPLOYMENT="$(mktemp)"
trap 'rm -f "$DEPLOYMENT"' EXIT
kubectl kustomize "$SCRIPT_DIR" | python3 "$SCRIPT_DIR/../../scripts/render_release.py" > "$DEPLOYMENT"

print_section "Checking the manifests"

MONITORING=(-f "$SCRIPT_DIR/servicemonitor.yaml" -f "$SCRIPT_DIR/prometheusrule.yaml")

kubectl apply --dry-run=client -f "$DEPLOYMENT"
if ! $SKIP_MONITORING; then
  kubectl apply --dry-run=client "${MONITORING[@]}"
fi
print_success "The manifests are complete and well-formed"

print_section "Checking the Secret"

if kubectl get secret token-saver-5000-secrets -n "$NAMESPACE" &> /dev/null; then
  print_success "Secret token-saver-5000-secrets exists"
else
  print_error "Secret token-saver-5000-secrets does not exist. The pod cannot start without it."
  print_info "Create it as described in secret.yaml, or run ./quickstart.sh"
  $DRY_RUN || exit 1
fi

print_section "Resources of the pod"

cpu_request=$(grep -A 2 "requests:" "$SCRIPT_DIR/deployment.yaml" | grep "cpu:" | awk '{print $2}' | tr -d '"')
memory_request=$(grep -A 2 "requests:" "$SCRIPT_DIR/deployment.yaml" | grep "memory:" | awk '{print $2}' | tr -d '"')
cpu_limit=$(grep -A 2 "limits:" "$SCRIPT_DIR/deployment.yaml" | grep "cpu:" | awk '{print $2}' | tr -d '"')
memory_limit=$(grep -A 2 "limits:" "$SCRIPT_DIR/deployment.yaml" | grep "memory:" | awk '{print $2}' | tr -d '"')

print_info "Requests: $cpu_request CPU, $memory_request memory"
print_info "Limits: $cpu_limit CPU, $memory_limit memory"

if $DRY_RUN; then
  print_section "Checking with the cluster"
  if kubectl get namespace "$NAMESPACE" &> /dev/null; then
    kubectl apply --dry-run=server -f "$DEPLOYMENT"
    $SKIP_MONITORING || kubectl apply --dry-run=server "${MONITORING[@]}"
    print_success "The cluster accepts all manifests"
  else
    print_info "Namespace $NAMESPACE does not exist, so the cluster cannot check the other resources"
  fi
  print_info "Apply the manifests with: ./validate.sh --apply"
else
  print_section "Applying the manifests"
  kubectl apply -f "$DEPLOYMENT"
  $SKIP_MONITORING || kubectl apply "${MONITORING[@]}"
  print_success "The manifests are applied"

  print_section "Waiting for the deployment"
  print_info "The time limit is 5 minutes."
  kubectl wait --for=condition=available --timeout=300s \
    deployment/token-saver-5000 -n "$NAMESPACE"

  print_section "Status"
  kubectl get pods,svc,pvc -n "$NAMESPACE"

  print_info "Show the logs: kubectl logs -n $NAMESPACE -l app=token-saver-5000 --tail=50"
  print_info "Open a connection: kubectl port-forward -n $NAMESPACE svc/token-saver-5000 8000:8000"
fi

print_section "Complete"
