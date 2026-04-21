#!/bin/bash

# --- Color Definitions ---
GREEN='\033[0;32m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BOLD='\033[1m'
NC='\033[0m' # No Color
GRAY='\033[0;90m'
WHITE='\033[1;37m'

# --- Formatting Utilities ---
print_header() {
    echo -e "${BLUE}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${CYAN}${BOLD}$1${NC}"
    echo -e "${BLUE}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

print_section() {
    echo ""
    echo -e "${CYAN}${BOLD}▶ $1${NC}"
    echo -e "${GRAY}────────────────────────────────────────────────────────────${NC}"
}

print_success() {
    echo -e "${GREEN}${BOLD}✓${NC} ${GREEN}$1${NC}"
}

print_error() {
    echo -e "${RED}${BOLD}✗${NC} ${RED}$1${NC}"
}

print_warning() {
    echo -e "${YELLOW}${BOLD}!${NC} ${YELLOW}$1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ${NC} ${BLUE}$1${NC}"
}

print_progress() {
    local current=$1
    local total=$2
    local percent=$((current * 100 / total))
    local filled=$((percent / 5))
    local empty=$((20 - filled))

    printf "  [${GREEN}"
    printf "%${filled}s" | tr ' ' '█'
    printf "${NC}"
    printf "%${empty}s" | tr ' ' '░'
    printf "${NC}] %3d%% (%d/%d)\n" "$percent" "$current" "$total"
}

# --- Large GA Progress Bar (40 characters) ---
print_ga_progress_bar() {
    local current=$1
    local total=$2
    local fitness=$3
    local percent=$((current * 100 / total))
    local filled=$((percent * 40 / 100))
    local empty=$((40 - filled))

    printf "    ${GREEN}"
    printf "%${filled}s" | tr ' ' '█'
    printf "${NC}"
    printf "%${empty}s" | tr ' ' '░'
    printf "${NC}\n"
}

# --- Display GA Statistics Box ---
print_ga_stats() {
    local gen=$1
    local total_gen=$2
    local fitness=$3
    local percent=$4

    echo -e "${BOLD}┌─────────────────────────────────────────────────┐${NC}"
    echo -e "${BOLD}│${NC} ${CYAN}GENETIC ALGORITHM OPTIMIZATION${NC}${BOLD}               │${NC}"
    echo -e "${BOLD}├─────────────────────────────────────────────────┤${NC}"
    printf "${BOLD}│${NC} Generation:  %3d / %-3d  ${BOLD}│${NC} Fitness: %-8.6f  ${BOLD}│${NC}\n" "$gen" "$total_gen" "$fitness"
    printf "${BOLD}│${NC} Progress:    %% %-3.0f      ${BOLD}│${NC}${NC}\n" "$percent"
    echo -e "${BOLD}├─────────────────────────────────────────────────┤${NC}"
    printf "${BOLD}│${NC} "
    print_ga_progress_bar "$gen" "$total_gen" "$fitness"
    printf "${BOLD}│${NC}\n"
    echo -e "${BOLD}└─────────────────────────────────────────────────┘${NC}"
}

# --- Main Execution Starts ---
print_header "ACADEMIC MINI-PROJECT: SOFT COMPUTING ROAD EXTRACTION"
echo -e "${CYAN}Optimization via Genetic Algorithm (GA) Feature Selection${NC}"
echo -e "${CYAN}Presentation-Ready Demonstration${NC}"
echo ""

# Setup log file
LOG_FILE="output/execution.log"
mkdir -p output
> "$LOG_FILE" # Clear previous log

# --- 1. Dependency Checks ---
print_section "System Dependency Validation"

if ! command -v octave &> /dev/null; then
    print_error "GNU Octave is not installed or not in PATH"
    echo "        Please install octave (e.g., 'sudo apt install octave') to run."
    exit 1
else
    OCT_VER=$(octave --version 2>/dev/null | head -n 1 | awk '{print $4}')
    print_success "GNU Octave installed (Version $OCT_VER)"
fi

# Check Python for HuggingFace integration
if ! command -v python3 &> /dev/null; then
    print_warning "Python3 not found - HuggingFace fallback mode will be disabled"
else
    PYTHON_VER=$(python3 --version 2>&1 | awk '{print $2}')
    print_success "Python3 available (Version $PYTHON_VER)"
fi

# --- 2. Dataset Integrity Checks ---
print_section "Dataset Integrity Verification"

if [ ! -d "dataset/images" ] || [ ! -d "dataset/gt" ]; then
    print_error "Dataset directory structure is missing"
    exit 1
fi

IMG_COUNT=$(ls -1 dataset/images/*.png 2>/dev/null | wc -l)
GT_COUNT=$(ls -1 dataset/gt/*.png 2>/dev/null | wc -l)

if [ "$IMG_COUNT" -eq 0 ]; then
    print_error "No satellite images found in dataset/images"
    exit 1
fi

if [ "$IMG_COUNT" -ne "$GT_COUNT" ]; then
    print_warning "Mismatch: $IMG_COUNT images vs $GT_COUNT ground truths (some metrics may be skipped)"
else
    print_success "Dataset verified: $IMG_COUNT images with matching ground truths"
fi

print_success "Output directory ready"

echo ""
echo -e "${GRAY}Detailed execution log will be saved to: ${LOG_FILE}${NC}"
echo ""

# --- 3. Execute Pipeline with Real-time Parsing ---
print_section "Processing Pipeline Initialization"
echo -e "${CYAN}Running Genetic Algorithm optimization and HuggingFace ensemble...${NC}"
echo ""

# Initialize tracking variables
CURRENT_IMAGE=0
TOTAL_IMAGES=$IMG_COUNT
HF_SUCCESS_COUNT=0
HF_FALLBACK_COUNT=0
GA_GEN_CURRENT=0
GA_GEN_TOTAL=0
GA_FITNESS=0

# Temporary file for Octave output
TEMP_LOG="/tmp/octave_output_$$.log"
> "$TEMP_LOG"

# Run Octave and capture output line by line
octave --no-gui --quiet --eval "road_edge_detection" 2>&1 | while IFS= read -r line; do
    # Log everything
    echo "$line" >> "$LOG_FILE"
    echo "$line" >> "$TEMP_LOG"

    # ═══════════════════════════════════════════════════════════════════
    # IMAGE PROCESSING MARKERS
    # ═══════════════════════════════════════════════════════════════════

    # New image started
    if [[ $line =~ ^\[IMG_START\] ]]; then
        if [[ $line =~ Image=([0-9]+)/([0-9]+)\ \|\ File=(.+)$ ]]; then
            CURRENT_IMAGE="${BASH_REMATCH[1]}"
            TOTAL_IMAGES="${BASH_REMATCH[2]}"
            FILENAME="${BASH_REMATCH[3]}"
            echo ""
            echo -e "${BLUE}${BOLD}─────────────────────────────────────────────────────────────────${NC}"
            echo -e "${BLUE}${BOLD}[IMAGE ${CURRENT_IMAGE}/${TOTAL_IMAGES}]${NC} ${CYAN}${FILENAME}${NC}"
            echo -e "${BLUE}${BOLD}─────────────────────────────────────────────────────────────────${NC}"

            # Initialize GA tracking for this image
            GA_GEN_CURRENT=0
            GA_GEN_TOTAL=0
            GA_FITNESS_BEST=0
            GA_PROCESSING=0
        fi
    fi

    # ═══════════════════════════════════════════════════════════════════
    # GA PROGRESS MARKERS
    # ═══════════════════════════════════════════════════════════════════

    # GA optimization started
    if [[ $line =~ ^\[GA_START\] ]]; then
        GA_PROCESSING=1
        GA_FITNESS_BEST=0
        echo ""
        echo -e "${CYAN}${BOLD}╔════════════════════════════════════════════════════════╗${NC}"
        echo -e "${CYAN}${BOLD}║  🧬 GENETIC ALGORITHM OPTIMIZATION IN PROGRESS 🧬      ║${NC}"
        echo -e "${CYAN}${BOLD}╚════════════════════════════════════════════════════════╝${NC}"
        echo ""
    fi

    # GA generation progress
    if [[ $line =~ ^\[GA_PROGRESS\] ]]; then
        if [[ $line =~ Gen\ ([0-9]+)/([0-9]+)\ \|\ Fitness\ ([0-9.]+)\ \|\ Progress\ ([0-9.]+)%$ ]]; then
            GA_GEN_CURRENT="${BASH_REMATCH[1]}"
            GA_GEN_TOTAL="${BASH_REMATCH[2]}"
            GA_FITNESS="${BASH_REMATCH[3]}"
            GA_PROGRESS="${BASH_REMATCH[4]}"

            # Track best fitness
            if awk "BEGIN {exit !($GA_FITNESS > $GA_FITNESS_BEST)}"; then
                GA_FITNESS_BEST="$GA_FITNESS"
            fi

            # Create visual progress bar (40 characters wide)
            FILLED=$(awk "BEGIN {printf \"%.0f\", $GA_PROGRESS / 2.5}")
            EMPTY=$((40 - FILLED))

            # Clear line and display large GA stats
            printf "\r"
            printf "  ${GREEN}"
            printf "%${FILLED}s" | tr ' ' '█'
            printf "${NC}"
            printf "%${empty}s" | tr ' ' '░'
            printf "${NC}  "
            printf "%3.0f%% │ Gen %3d/%-3d │ Fitness: ${YELLOW}%.6f${NC} │ Best: ${GREEN}%.6f${NC}  " \
                "$GA_PROGRESS" "$GA_GEN_CURRENT" "$GA_GEN_TOTAL" "$GA_FITNESS" "$GA_FITNESS_BEST"
        fi
    fi

    # GA optimization complete
    if [[ $line =~ ^\[GA_COMPLETE\] ]]; then
        echo ""
        echo ""
        echo -e "  ${GREEN}${BOLD}✓ GA Optimization Complete${NC}"
        echo -e "  ${GREEN}  Final Best Fitness: ${YELLOW}${GA_FITNESS_BEST}${NC}"
        echo ""
    fi

    # ═══════════════════════════════════════════════════════════════════
    # HUGGINGFACE STATUS MARKERS
    # ═══════════════════════════════════════════════════════════════════

    # HF processing started
    if [[ $line =~ ^\[HF_START\] ]]; then
        echo -e "  ${CYAN}HuggingFace:${NC} Invoking SegFormer model…"
    fi

    # HF success
    if [[ $line =~ ^\[HF_SUCCESS\] ]]; then
        if [[ $line =~ HuggingFace\ produced\ ([0-9]+)\ road\ pixels$ ]]; then
            HF_PIXELS="${BASH_REMATCH[1]}"
            echo -e "  ${GREEN}✓ HF Detection:${NC} ${HF_PIXELS} pixels"
            ((HF_SUCCESS_COUNT++))
        fi
    fi

    # HF fallback (empty output)
    if [[ $line =~ ^\[HF_FALLBACK\] ]]; then
        echo -e "  ${YELLOW}⚠ HF fallback${NC} (empty output)"
        ((HF_FALLBACK_COUNT++))
    fi

    # HF failed entirely
    if [[ $line =~ ^\[HF_FAILED\] ]]; then
        if [[ $line =~ status=([0-9]+) ]]; then
            HF_STATUS="${BASH_REMATCH[1]}"
            echo -e "  ${YELLOW}⚠ HF fallback${NC} (status: ${HF_STATUS})"
            ((HF_FALLBACK_COUNT++))
        fi
    fi

    # Ensemble created
    if [[ $line =~ ^\[ENSEMBLE\] ]]; then
        echo -e "  ${GREEN}✓${NC} Ensemble created"
    fi

    # ═══════════════════════════════════════════════════════════════════
    # FINAL METRICS FOR IMAGE
    # ═══════════════════════════════════════════════════════════════════

    if [[ $line =~ ^\[METRICS\] ]]; then
        # Parse metrics and display - ONLY F1-Score as key metric
        if [[ $line =~ F1-Score:\ ([0-9.]+)$ ]]; then
            F1="${BASH_REMATCH[1]}"
            echo -e "  ${CYAN}Result:${NC} F1-Score = ${GREEN}${F1}${NC}"
        elif [[ $line =~ Metrics\ skipped ]]; then
            echo -e "  ${YELLOW}Metrics skipped${NC} (no ground truth)"
        fi
    fi

    # Parse aggregate statistics header
    if [[ $line =~ PIPELINE\ EXECUTION\ COMPLETE ]] || [[ $line =~ FINAL\ RESULTS\ SUMMARY ]]; then
        echo ""
        print_section "Pipeline Statistics"
    fi

    # Parse performance metrics (mean, median, std)
    if [[ $line =~ mean= ]]; then
        if [[ $line =~ Precision ]]; then
            echo -e "  ${CYAN}Precision:${NC}  $line" | sed 's/.*mean=/mean=/' | sed "s|${NC}||g"
        elif [[ $line =~ Recall ]]; then
            echo -e "  ${CYAN}Recall:${NC}     $line" | sed 's/.*mean=/mean=/' | sed "s|${NC}||g"
        elif [[ $line =~ F1-Score ]]; then
            echo -e "  ${CYAN}F1-Score:${NC}   $line" | sed 's/.*mean=/mean=/' | sed "s|${NC}||g"
        elif [[ $line =~ IoU ]]; then
            echo -e "  ${CYAN}IoU:${NC}        $line" | sed 's/.*mean=/mean=/' | sed "s|${NC}||g"
        elif [[ $line =~ Exec\ time ]]; then
            echo -e "  ${CYAN}Exec Time:${NC}  $line" | sed 's/.*mean=/mean=/' | sed "s|${NC}||g"
        fi
    fi

    # Parse acceptance criteria
    if [[ $line =~ ACCEPTANCE\ CRITERIA ]] || [[ $line =~ Target\ Performance ]]; then
        echo ""
        print_section "Acceptance Criteria Evaluation"
    fi

    if [[ $line =~ \[\ PASS\ \] ]] || [[ $line =~ \[\ FAIL\ \] ]]; then
        STATUS_COLOR="${GREEN}"
        if [[ $line =~ FAIL ]]; then
            STATUS_COLOR="${YELLOW}"
        fi
        echo -e "  ${STATUS_COLOR}${line}${NC}"
    fi

    # Parse final summary messages
    if [[ $line =~ saved\ to ]]; then
        echo -e "  ${GREEN}✓${NC} ${CYAN}${line}${NC}"
    fi

done

# Capture Octave exit status
EXEC_STATUS=$?

# --- 4. Generate Presentation Summary ---
print_section "GA Processing Summary"

# Use the internal counters accumulated during the run
echo ""
echo -e "  ${CYAN}Images processed with GA:${NC}   ${WHITE}${CURRENT_IMAGE}/${IMG_COUNT}${NC}"
echo -e "  ${CYAN}GA optimizations completed:${NC} ${GREEN}${CURRENT_IMAGE}${NC}"
echo -e "  ${CYAN}HuggingFace success rate:${NC}  ${GREEN}${HF_SUCCESS_COUNT}${NC} / ${YELLOW}${HF_FALLBACK_COUNT}${NC} fallbacks"

echo ""
echo -e "${GRAY}Full execution details: ${LOG_FILE}${NC}"
echo ""

# --- 5. Final Result Presentation ---
print_header "🧬 GENETIC ALGORITHM DEMONSTRATION COMPLETE 🧬"

if [ $EXEC_STATUS -eq 0 ]; then
    print_success "GA Pipeline Executed Successfully"
    echo ""
    echo -e "  ${CYAN}All images processed with Genetic Algorithm optimization${NC}"
    echo -e "  ${CYAN}HuggingFace ensemble masks created where available${NC}"
else
    print_error "Pipeline Execution Failed"
    echo ""
    echo -e "${YELLOW}Check the log file for details:${NC}"
    echo -e "  ${CYAN}${LOG_FILE}${NC}"
fi

# Clean up temp file
rm -f "$TEMP_LOG"

echo ""
print_header "END OF DEMONSTRATION"

exit $EXEC_STATUS
