#!/bin/bash
#
# validate.sh - Validate Kubernetes manifests for Token Saver 5000
#
# Usage: ./validate.sh [options]
#
# Options:
#   --dry-run          Perform dry-run validation (default)
#   --apply            Actually apply manifests (use with caution!)
#   --skip-monitoring  Skip ServiceMonitor and PrometheusRule (if Prometheus Operator not installed)
#   --help             Show this help message

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default values
DRY_RUN=true
NAMESPACE="token-saver-5000"
SKIP_MONITORING=false
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Parse arguments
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
      head -n 11 "$0" | tail -n 9
      exit 0
      ;;
    *)
      echo -e "${RED}Unknown option: $1${NC}"
      exit 1
      ;;
  esac
done

# Helper functions
print_section() {
  echo -e "\n${GREEN}=== $1 ===${NC}"
}

print_info() {
  echo -e "${YELLOW}[INFO]${NC} $1"
}

print_success() {
  echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_error() {
  echo -e "${RED}[ERROR]${NC} $1"
}

check_command() {
  if ! command -v "$1" &> /dev/null; then
    print_error "$1 is not installed. Please install it first."
    return 1
  fi
  return 0
}

# Validation steps
print_section "Validating Prerequisites"

# Check kubectl
if ! check_command kubectl; then
  exit 1
fi
print_success "kubectl found: $(kubectl version --client --short 2>/dev/null || echo 'installed')"

# Check cluster connectivity
if ! kubectl cluster-info &> /dev/null; then
  print_error "Cannot connect to Kubernetes cluster. Check your kubeconfig."
  exit 1
fi
print_success "Connected to cluster: $(kubectl config current-context)"

print_section "Checking Optional Components"

# Check Prometheus Operator (for ServiceMonitor/PrometheusRule)
if ! $SKIP_MONITORING; then
  if kubectl get crd servicemonitors.monitoring.coreos.com &> /dev/null; then
    print_success "Prometheus Operator is installed (ServiceMonitor/PrometheusRule will work)"
  else
    print_error "Prometheus Operator not found, skipping ServiceMonitor and PrometheusRule"
    SKIP_MONITORING=true
    print_info "Install: helm install prometheus prometheus-community/kube-prometheus-stack"
  fi
fi

DEPLOYMENT="$(mktemp)"
trap 'rm -f "$DEPLOYMENT"' EXIT
kubectl kustomize "$SCRIPT_DIR" | python3 "$SCRIPT_DIR/../../scripts/render_release.py" > "$DEPLOYMENT"

# Validate manifests
print_section "Validating Manifests"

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
  print_error "Secret token-saver-5000-secrets is missing; the pod cannot start without it"
  print_info "Create it as described in secret.yaml, or run ./quickstart.sh"
  $DRY_RUN || exit 1
fi

# Validate resource limits
print_section "Validating Resource Configuration"

cpu_request=$(grep -A 2 "requests:" "$SCRIPT_DIR/deployment.yaml" | grep "cpu:" | awk '{print $2}' | tr -d '"')
memory_request=$(grep -A 2 "requests:" "$SCRIPT_DIR/deployment.yaml" | grep "memory:" | awk '{print $2}' | tr -d '"')
cpu_limit=$(grep -A 2 "limits:" "$SCRIPT_DIR/deployment.yaml" | grep "cpu:" | awk '{print $2}' | tr -d '"')
memory_limit=$(grep -A 2 "limits:" "$SCRIPT_DIR/deployment.yaml" | grep "memory:" | awk '{print $2}' | tr -d '"')

print_info "Resource requests: CPU=$cpu_request, Memory=$memory_request"
print_info "Resource limits: CPU=$cpu_limit, Memory=$memory_limit"

# Dry-run or apply
print_section "Deployment Action"

if $DRY_RUN; then
  if kubectl get namespace "$NAMESPACE" &> /dev/null; then
    print_info "Asking the cluster whether it accepts the manifests (--dry-run=server)..."
    kubectl apply --dry-run=server -f "$DEPLOYMENT"
    $SKIP_MONITORING || kubectl apply --dry-run=server "${MONITORING[@]}"
    print_success "The cluster accepts all manifests"
  else
    print_info "Namespace $NAMESPACE does not exist yet, so the cluster cannot check the rest"
  fi
  print_info "To apply manifests, run: ./validate.sh --apply"

else
  kubectl apply -f "$DEPLOYMENT"
  $SKIP_MONITORING || kubectl apply "${MONITORING[@]}"
  print_success "All manifests applied successfully!"

  # Wait for deployment
  print_info "Waiting for deployment to be ready..."
  kubectl wait --for=condition=available --timeout=300s \
    deployment/token-saver-5000 -n "$NAMESPACE"

  # Show status
  print_section "Deployment Status"
  kubectl get pods,svc,pvc -n "$NAMESPACE"

  print_info "Check logs: kubectl logs -n $NAMESPACE -l app=token-saver-5000 --tail=50"
  print_info "Connect: kubectl port-forward -n $NAMESPACE svc/token-saver-5000 8000:8000"
fi

print_section "Validation Complete"
