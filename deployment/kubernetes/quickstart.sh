#!/bin/bash
#
# Deploy Token Saver 5000 to the current Kubernetes context, or remove it.
#
# Usage: IMAGE_DIGEST=sha256:... ./quickstart.sh [options]
#
# IMAGE_DIGEST is the digest of the image to deploy. --delete does not need it.
#
# Options:
#   --skip-monitoring  Do not create the Prometheus Operator resources
#   --delete           Remove the deployment
#   --help             Show this help

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# The manifests name this namespace themselves
NAMESPACE="token-saver-5000"
SKIP_MONITORING=false
DELETE_MODE=false
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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

check_prereqs() {
  local missing=0

  if ! command -v kubectl &> /dev/null; then
    print_error "kubectl is not installed"
    missing=1
  fi

  if ! kubectl cluster-info &> /dev/null; then
    print_error "kubectl cannot reach the cluster"
    missing=1
  fi

  if [[ -z "${IMAGE_DIGEST:-}" ]]; then
    print_error "IMAGE_DIGEST is not set. See --help."
    missing=1
  fi

  return $missing
}

deploy() {
  print_section "Checking prerequisites"
  check_prereqs || exit 1
  print_success "kubectl can reach the cluster"

  if ! $SKIP_MONITORING && ! kubectl get crd servicemonitors.monitoring.coreos.com &> /dev/null; then
    print_info "Prometheus Operator is not installed. Monitoring resources are skipped."
    SKIP_MONITORING=true
  elif ! $SKIP_MONITORING; then
    print_success "Prometheus Operator is installed"
  fi

  DEPLOYMENT="$(mktemp)"
  trap 'rm -f "$DEPLOYMENT"' EXIT
  kubectl kustomize "$SCRIPT_DIR" | python3 "$SCRIPT_DIR/../../scripts/render_release.py" > "$DEPLOYMENT"

  print_section "Creating namespace $NAMESPACE"
  kubectl apply -f "$SCRIPT_DIR/namespace.yaml"

  # Create the token once; an existing one is never replaced
  print_section "Checking the access token"
  if kubectl get secret token-saver-5000-secrets -n "$NAMESPACE" &> /dev/null; then
    print_success "Secret token-saver-5000-secrets exists and is not changed"
  else
    kubectl create secret generic token-saver-5000-secrets \
      --namespace="$NAMESPACE" --from-literal=mcp-token="$(openssl rand -hex 32)"
    print_success "Secret token-saver-5000-secrets created with a random token"
  fi

  print_section "Applying the manifests"
  kubectl apply -f "$DEPLOYMENT"

  if ! $SKIP_MONITORING; then
    print_section "Applying the monitoring resources"
    kubectl apply -f "$SCRIPT_DIR/servicemonitor.yaml" -n "$NAMESPACE"
    kubectl apply -f "$SCRIPT_DIR/prometheusrule.yaml" -n "$NAMESPACE"
  fi

  print_section "Waiting for the deployment"
  print_info "The cluster downloads the image first. The time limit is 5 minutes."

  if kubectl wait --for=condition=available --timeout=300s \
    deployment/token-saver-5000 -n "$NAMESPACE" &> /dev/null; then
    print_success "The deployment is available"
  else
    print_error "The deployment is not available after 5 minutes. Show the logs:"
    print_info "kubectl logs -n $NAMESPACE -l app=token-saver-5000 --tail=50"
    exit 1
  fi

  print_section "Status"
  kubectl get pods,svc,pvc -n "$NAMESPACE"

  print_section "Next steps"
  print_info "1. Show the token that MCP clients need:"
  echo "     kubectl get secret token-saver-5000-secrets -n $NAMESPACE -o jsonpath='{.data.mcp-token}' | base64 -d"
  print_info "2. Make the server available on this computer, at http://localhost:8000/mcp:"
  echo "     kubectl port-forward -n $NAMESPACE svc/token-saver-5000 8000:8000"
  print_info "3. Follow the logs:"
  echo "     kubectl logs -n $NAMESPACE -l app=token-saver-5000 --tail=50 -f"
  print_info "4. For access from other computers, see the Ingress section in README.md"
}

delete() {
  print_section "Removing Token Saver 5000 from namespace $NAMESPACE"

  read -p "Remove Token Saver 5000 from '$NAMESPACE'? [y/N] " -n 1 -r
  echo
  if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    print_info "Cancelled"
    exit 0
  fi

  if ! $SKIP_MONITORING && kubectl get crd servicemonitors.monitoring.coreos.com &> /dev/null; then
    print_info "Deleting the monitoring resources"
    kubectl delete --ignore-not-found=true \
      -f "$SCRIPT_DIR/servicemonitor.yaml" -f "$SCRIPT_DIR/prometheusrule.yaml"
  fi

  # Everything except the namespace, the Secret and the volume with the documents
  print_info "Deleting the application"
  kubectl delete deployment,service,hpa,pdb,networkpolicy,configmap -n "$NAMESPACE" \
    -l app=token-saver-5000 --ignore-not-found=true

  read -p "Also delete namespace '$NAMESPACE' with all documents and the token? [y/N] " -n 1 -r
  echo
  if [[ $REPLY =~ ^[Yy]$ ]]; then
    kubectl delete namespace "$NAMESPACE" --ignore-not-found=true
    print_success "Namespace deleted"
  else
    print_info "The namespace, the documents and the token are kept"
  fi
}

if $DELETE_MODE; then
  delete
else
  deploy
fi
