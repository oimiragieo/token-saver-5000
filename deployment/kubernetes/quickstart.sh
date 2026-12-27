#!/bin/bash
#
# quickstart.sh - One-command deployment for Token Saver 5000 on Kubernetes
#
# Usage: ./quickstart.sh [options]
#
# Options:
#   --skip-monitoring  Skip Prometheus Operator resources (if not installed)
#   --delete           Delete deployment instead of creating
#   --help             Show this help message
#
# Examples:
#   ./quickstart.sh                    # Deploy
#   ./quickstart.sh --skip-monitoring  # Deploy without monitoring
#   ./quickstart.sh --delete           # Delete deployment

set -euo pipefail

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# The manifests name this namespace themselves
NAMESPACE="token-saver-5000"
SKIP_MONITORING=false
DELETE_MODE=false
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --skip-monitoring)
      SKIP_MONITORING=true
      shift
      ;;
    --delete)
      DELETE_MODE=true
      shift
      ;;
    --help)
      head -n 14 "$0" | tail -n 12
      exit 0
      ;;
    *)
      echo -e "${RED}Unknown option: $1${NC}"
      exit 1
      ;;
  esac
done

# Helper functions
print_banner() {
  echo -e "${BLUE}"
  echo "╔═══════════════════════════════════════════════════════════╗"
  echo "║                                                           ║"
  echo "║           Token Saver 5000 - Kubernetes Deploy           ║"
  echo "║                                                           ║"
  echo "╚═══════════════════════════════════════════════════════════╝"
  echo -e "${NC}"
}

print_section() {
  echo -e "\n${GREEN}▶ $1${NC}"
}

print_info() {
  echo -e "  ${YELLOW}ℹ${NC} $1"
}

print_success() {
  echo -e "  ${GREEN}✓${NC} $1"
}

print_error() {
  echo -e "  ${RED}✗${NC} $1"
}

check_prereqs() {
  local missing=0

  if ! command -v kubectl &> /dev/null; then
    print_error "kubectl not found"
    missing=1
  fi

  if ! kubectl cluster-info &> /dev/null; then
    print_error "Cannot connect to Kubernetes cluster"
    missing=1
  fi

  if [[ $missing -eq 1 ]]; then
    return 1
  fi

  return 0
}

# Main deployment function
deploy() {
  print_banner

  # Check prerequisites
  print_section "Checking Prerequisites"
  if ! check_prereqs; then
    print_error "Prerequisites check failed"
    exit 1
  fi
  print_success "kubectl found and cluster accessible"

  # Check optional components
  if ! $SKIP_MONITORING && ! kubectl get crd servicemonitors.monitoring.coreos.com &> /dev/null; then
    print_info "Prometheus Operator not found (using --skip-monitoring)"
    SKIP_MONITORING=true
  elif ! $SKIP_MONITORING; then
    print_success "Prometheus Operator detected"
  fi

  DEPLOYMENT="$(mktemp)"
  trap 'rm -f "$DEPLOYMENT"' EXIT
  kubectl kustomize "$SCRIPT_DIR" | python3 "$SCRIPT_DIR/../../scripts/render_release.py" > "$DEPLOYMENT"

  # Create namespace
  print_section "Creating Namespace: $NAMESPACE"
  kubectl apply -f "$SCRIPT_DIR/namespace.yaml"

  # Create the token once; an existing one is never replaced
  print_section "Checking Secret"
  if kubectl get secret token-saver-5000-secrets -n "$NAMESPACE" &> /dev/null; then
    print_success "Secret exists"
  else
    kubectl create secret generic token-saver-5000-secrets \
      --namespace="$NAMESPACE" --from-literal=mcp-token="$(openssl rand -hex 32)"
    print_success "Secret created with a random token"
  fi

  # Apply everything else
  print_section "Deploying Application"
  kubectl apply -f "$DEPLOYMENT"

  # Apply monitoring (if not skipped)
  if ! $SKIP_MONITORING; then
    print_section "Setting up Monitoring"
    kubectl apply -f "$SCRIPT_DIR/servicemonitor.yaml" -n "$NAMESPACE"
    kubectl apply -f "$SCRIPT_DIR/prometheusrule.yaml" -n "$NAMESPACE"
    print_success "Monitoring configured"
  fi

  # Wait for deployment
  print_section "Waiting for Deployment"
  print_info "This may take 1-2 minutes (downloading the image)..."

  if kubectl wait --for=condition=available --timeout=300s \
    deployment/token-saver-5000 -n "$NAMESPACE" &> /dev/null; then
    print_success "Deployment ready!"
  else
    print_error "Deployment timeout - check pod logs"
    print_info "kubectl logs -n $NAMESPACE -l app=token-saver-5000 --tail=50"
    exit 1
  fi

  # Show status
  print_section "Deployment Status"
  kubectl get pods,svc,pvc -n "$NAMESPACE"

  # Show next steps
  print_section "Next Steps"
  print_info "1. Show the token that MCP clients need:"
  echo "     kubectl get secret token-saver-5000-secrets -n $NAMESPACE -o jsonpath='{.data.mcp-token}' | base64 -d"
  print_info "2. Make the server available on this computer, at http://localhost:8000/mcp:"
  echo "     kubectl port-forward -n $NAMESPACE svc/token-saver-5000 8000:8000"
  print_info "3. View logs:"
  echo "     kubectl logs -n $NAMESPACE -l app=token-saver-5000 --tail=50 -f"
  print_info "4. For access from other computers, see the Ingress section in README.md"

  echo -e "\n${GREEN}✓ Deployment complete!${NC}\n"
}

# Delete deployment
delete() {
  print_banner

  print_section "Deleting Deployment from: $NAMESPACE"

  # Confirm deletion
  read -p "Are you sure you want to delete Token Saver 5000 from '$NAMESPACE'? [y/N] " -n 1 -r
  echo
  if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    print_info "Deletion cancelled"
    exit 0
  fi

  # Delete monitoring
  if ! $SKIP_MONITORING && kubectl get crd servicemonitors.monitoring.coreos.com &> /dev/null; then
    print_info "Deleting monitoring resources..."
    kubectl delete --ignore-not-found=true \
      -f "$SCRIPT_DIR/servicemonitor.yaml" -f "$SCRIPT_DIR/prometheusrule.yaml"
  fi

  # Everything except the namespace, the Secret and the volume with the documents
  print_info "Deleting the application..."
  kubectl delete deployment,service,hpa,pdb,networkpolicy,configmap -n "$NAMESPACE" \
    -l app=token-saver-5000 --ignore-not-found=true

  # Delete namespace (optional)
  read -p "Delete namespace '$NAMESPACE' as well, WITH ALL DOCUMENTS and the token? [y/N] " -n 1 -r
  echo
  if [[ $REPLY =~ ^[Yy]$ ]]; then
    kubectl delete namespace "$NAMESPACE" --ignore-not-found=true
    print_success "Namespace deleted"
  else
    print_info "Namespace, documents and token preserved"
  fi

  echo -e "\n${GREEN}✓ Deletion complete!${NC}\n"
}

# Main execution
if $DELETE_MODE; then
  delete
else
  deploy
fi
