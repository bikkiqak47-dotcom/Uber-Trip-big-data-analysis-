#!/bin/bash
# ================================================================
# UBER TRIP BIG DATA ANALYSIS - COMPLETE SETUP & RUN SCRIPT
# ================================================================
# Usage:
#   chmod +x run.sh
#   ./run.sh setup      # First time: install everything
#   ./run.sh analysis   # Run Spark analysis only
#   ./run.sh dashboard  # Launch Streamlit dashboard only
#   ./run.sh all        # Run analysis + launch dashboard
#   ./run.sh            # Interactive menu
# ================================================================

# Colors for terminal output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
NC='\033[0m' # No Color
BOLD='\033[1m'

# Project directory (auto-detect)
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$PROJECT_DIR/venv"
DATASET="$PROJECT_DIR/uber_trips_dataset_50k.csv"

# ================================================================
# HELPER FUNCTIONS
# ================================================================

print_banner() {
    echo ""
    echo -e "${CYAN}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║                                                              ║${NC}"
    echo -e "${CYAN}║${BOLD}   🚗  UBER TRIP BIG DATA ANALYSIS                           ${NC}${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}       using Apache Spark                                     ${CYAN}║${NC}"
    echo -e "${CYAN}║                                                              ║${NC}"
    echo -e "${CYAN}║${NC}   PySpark • Spark SQL • MLlib • Streaming • Streamlit       ${CYAN}║${NC}"
    echo -e "${CYAN}║                                                              ║${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""
}

print_step() {
    echo ""
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BOLD}${BLUE}  $1${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

print_ok() {
    echo -e "  ${GREEN}✓${NC} $1"
}

print_warn() {
    echo -e "  ${YELLOW}⚠${NC} $1"
}

print_err() {
    echo -e "  ${RED}✗${NC} $1"
}

print_info() {
    echo -e "  ${CYAN}ℹ${NC} $1"
}

# ================================================================
# CHECK PREREQUISITES
# ================================================================

check_python() {
    if command -v python3 &>/dev/null; then
        PY_VERSION=$(python3 --version 2>&1)
        print_ok "Python: $PY_VERSION"
        return 0
    else
        print_err "Python3 not found!"
        echo -e "     Run: ${YELLOW}sudo apt install python3 python3-full python3-venv${NC}"
        return 1
    fi
}

check_java() {
    if command -v java &>/dev/null; then
        JAVA_VERSION=$(java -version 2>&1 | head -1)
        print_ok "Java: $JAVA_VERSION"
        return 0
    else
        print_err "Java not found! (Required by Apache Spark)"
        echo -e "     Run: ${YELLOW}sudo apt install default-jdk${NC}"
        return 1
    fi
}

check_dataset() {
    if [ -f "$DATASET" ]; then
        LINES=$(wc -l < "$DATASET")
        SIZE=$(du -h "$DATASET" | cut -f1)
        print_ok "Dataset: $SIZE ($LINES lines)"
        return 0
    else
        print_err "Dataset not found: $DATASET"
        return 1
    fi
}

check_venv() {
    if [ -d "$VENV_DIR" ] && [ -f "$VENV_DIR/bin/activate" ]; then
        print_ok "Virtual environment: $VENV_DIR"
        return 0
    else
        print_warn "Virtual environment not found"
        return 1
    fi
}

check_all() {
    print_step "CHECKING PREREQUISITES"
    
    local all_ok=true
    
    check_python || all_ok=false
    check_java || all_ok=false
    check_dataset || all_ok=false
    check_venv
    
    if [ "$all_ok" = false ]; then
        echo ""
        print_err "Some prerequisites are missing. Run: ${YELLOW}./run.sh setup${NC}"
        return 1
    fi
    
    return 0
}

# ================================================================
# SETUP (First-time installation)
# ================================================================

do_setup() {
    print_step "STEP 1/4: INSTALLING SYSTEM DEPENDENCIES"
    
    # Check if we need sudo
    if command -v sudo &>/dev/null; then
        SUDO="sudo"
    else
        SUDO=""
    fi
    
    echo -e "  Installing python3-full, python3-venv, default-jdk..."
    $SUDO apt update -qq 2>/dev/null
    $SUDO apt install -y python3-full python3-venv default-jdk 2>&1 | tail -3
    
    check_python
    check_java
    
    # ----
    print_step "STEP 2/4: CREATING VIRTUAL ENVIRONMENT"
    
    if [ -d "$VENV_DIR" ]; then
        print_warn "Virtual environment already exists. Recreating..."
        rm -rf "$VENV_DIR"
    fi
    
    python3 -m venv "$VENV_DIR"
    
    if [ $? -eq 0 ]; then
        print_ok "Virtual environment created at: $VENV_DIR"
    else
        print_err "Failed to create virtual environment!"
        echo -e "     Try: ${YELLOW}sudo apt install python3-full python3-venv${NC}"
        exit 1
    fi
    
    # ----
    print_step "STEP 3/4: INSTALLING PYTHON PACKAGES"
    
    source "$VENV_DIR/bin/activate"
    
    # Upgrade pip first
    pip install --upgrade pip 2>&1 | tail -1
    print_ok "pip upgraded"
    
    # Install requirements
    echo -e "  Installing packages (this may take 2-3 minutes)..."
    pip install -r "$PROJECT_DIR/requirements.txt" 2>&1 | grep -E "^(Successfully|Requirement|Collecting|Installing)" | head -20
    
    if [ $? -eq 0 ]; then
        print_ok "All packages installed successfully!"
    else
        print_err "Some packages failed to install"
    fi
    
    # ----
    print_step "STEP 4/4: VERIFYING INSTALLATION"
    
    python3 -c "import pyspark; print(f'  PySpark {pyspark.__version__}')" 2>/dev/null && print_ok "PySpark ready" || print_err "PySpark not installed"
    python3 -c "import streamlit; print(f'  Streamlit {streamlit.__version__}')" 2>/dev/null && print_ok "Streamlit ready" || print_err "Streamlit not installed"
    python3 -c "import plotly; print(f'  Plotly {plotly.__version__}')" 2>/dev/null && print_ok "Plotly ready" || print_err "Plotly not installed"
    python3 -c "import pandas; print(f'  Pandas {pandas.__version__}')" 2>/dev/null && print_ok "Pandas ready" || print_err "Pandas not installed"
    python3 -c "import numpy; print(f'  NumPy {numpy.__version__}')" 2>/dev/null && print_ok "NumPy ready" || print_err "NumPy not installed"
    
    check_java
    check_dataset
    
    deactivate 2>/dev/null
    
    echo ""
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}${BOLD}  ✅ SETUP COMPLETE!${NC}"
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    echo -e "  Next steps:"
    echo -e "    ${CYAN}./run.sh all${NC}        → Run analysis + dashboard"
    echo -e "    ${CYAN}./run.sh analysis${NC}   → Run Spark analysis only"
    echo -e "    ${CYAN}./run.sh dashboard${NC}  → Launch dashboard only"
    echo ""
}

# ================================================================
# ACTIVATE VENV
# ================================================================

activate_venv() {
    if [ ! -f "$VENV_DIR/bin/activate" ]; then
        print_err "Virtual environment not found!"
        echo -e "     Run: ${YELLOW}./run.sh setup${NC}"
        exit 1
    fi
    source "$VENV_DIR/bin/activate"
    print_ok "Virtual environment activated"
}

# ================================================================
# RUN SPARK ANALYSIS
# ================================================================

do_analysis() {
    print_step "RUNNING SPARK BIG DATA ANALYSIS"
    
    activate_venv
    check_dataset || exit 1
    
    echo ""
    echo -e "  ${CYAN}This will:${NC}"
    echo -e "    • Load 50,000+ trip records"
    echo -e "    • Process with 8 parallel partitions"
    echo -e "    • Run 7+ Spark SQL analytics queries"
    echo -e "    • Train Random Forest ML model"
    echo -e "    • Detect demand anomalies"
    echo -e "    • Simulate real-time streaming"
    echo -e "    • Save results to analysis_results.json"
    echo ""
    echo -e "  ${YELLOW}Estimated time: 2-4 minutes${NC}"
    echo ""
    
    cd "$PROJECT_DIR"
    
    START_TIME=$(date +%s)
    
    python3 main.py --no-dashboard
    
    EXIT_CODE=$?
    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))
    
    echo ""
    if [ $EXIT_CODE -eq 0 ]; then
        echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo -e "${GREEN}${BOLD}  ✅ ANALYSIS COMPLETE! (${ELAPSED}s)${NC}"
        echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo ""
        
        if [ -f "$PROJECT_DIR/analysis_results.json" ]; then
            SIZE=$(du -h "$PROJECT_DIR/analysis_results.json" | cut -f1)
            print_ok "Results saved: analysis_results.json ($SIZE)"
        fi
    else
        echo -e "${RED}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
        echo -e "${RED}${BOLD}  ❌ ANALYSIS FAILED (exit code: $EXIT_CODE)${NC}"
        echo -e "${RED}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    fi
    
    deactivate 2>/dev/null
    return $EXIT_CODE
}

# ================================================================
# LAUNCH STREAMLIT DASHBOARD
# ================================================================

do_dashboard() {
    print_step "LAUNCHING STREAMLIT DASHBOARD"
    
    activate_venv
    
    # Check if analysis results exist
    if [ ! -f "$PROJECT_DIR/analysis_results.json" ]; then
        print_err "No analysis results found!"
        echo -e "     Run analysis first: ${YELLOW}./run.sh analysis${NC}"
        deactivate 2>/dev/null
        exit 1
    fi
    
    print_ok "Results file found: analysis_results.json"
    echo ""
    echo -e "  ${CYAN}Dashboard launching at:${NC}"
    echo -e "    ${BOLD}http://localhost:8501${NC}"
    echo ""
    echo -e "  ${YELLOW}Press Ctrl+C to stop the dashboard${NC}"
    echo ""
    
    cd "$PROJECT_DIR"
    
    python3 -m streamlit run dashboard.py \
        --server.headless true \
        --browser.gatherUsageStats false \
        --theme.base dark \
        --server.port 8501
    
    deactivate 2>/dev/null
}

# ================================================================
# RUN ALL (Analysis + Dashboard)
# ================================================================

do_all() {
    do_analysis
    
    if [ $? -eq 0 ]; then
        echo ""
        echo -e "  ${CYAN}Analysis done! Launching dashboard in 3 seconds...${NC}"
        sleep 3
        do_dashboard
    fi
}

# ================================================================
# INTERACTIVE MENU
# ================================================================

show_menu() {
    print_banner
    
    echo -e "  ${BOLD}Select an option:${NC}"
    echo ""
    echo -e "    ${CYAN}1)${NC} 🔧  Setup          - Install dependencies (first time)"
    echo -e "    ${CYAN}2)${NC} 🚀  Run All         - Spark analysis + dashboard"
    echo -e "    ${CYAN}3)${NC} ⚡  Analysis Only   - Run Spark analysis"
    echo -e "    ${CYAN}4)${NC} 📊  Dashboard Only  - Launch Streamlit dashboard"
    echo -e "    ${CYAN}5)${NC} 🔍  Check Status    - Verify prerequisites"
    echo -e "    ${CYAN}0)${NC} 🚪  Exit"
    echo ""
    
    read -p "  Enter choice [0-5]: " choice
    
    case $choice in
        1) do_setup ;;
        2) do_all ;;
        3) do_analysis ;;
        4) do_dashboard ;;
        5) check_all ;;
        0) echo -e "\n  ${GREEN}Goodbye! 👋${NC}\n"; exit 0 ;;
        *) echo -e "\n  ${RED}Invalid choice!${NC}"; sleep 1; show_menu ;;
    esac
}

# ================================================================
# MAIN ENTRY POINT
# ================================================================

cd "$PROJECT_DIR"

case "${1:-}" in
    setup)     print_banner; do_setup ;;
    analysis)  print_banner; do_analysis ;;
    dashboard) print_banner; do_dashboard ;;
    all)       print_banner; do_all ;;
    check)     print_banner; check_all ;;
    help|-h|--help)
        print_banner
        echo -e "  ${BOLD}Usage:${NC}"
        echo -e "    ./run.sh setup      ${CYAN}# First time setup${NC}"
        echo -e "    ./run.sh all        ${CYAN}# Run analysis + dashboard${NC}"
        echo -e "    ./run.sh analysis   ${CYAN}# Spark analysis only${NC}"
        echo -e "    ./run.sh dashboard  ${CYAN}# Dashboard only${NC}"
        echo -e "    ./run.sh check      ${CYAN}# Verify prerequisites${NC}"
        echo -e "    ./run.sh            ${CYAN}# Interactive menu${NC}"
        echo ""
        ;;
    "")        show_menu ;;
    *)
        echo -e "${RED}Unknown command: $1${NC}"
        echo -e "Run ${YELLOW}./run.sh help${NC} for usage"
        exit 1
        ;;
esac
