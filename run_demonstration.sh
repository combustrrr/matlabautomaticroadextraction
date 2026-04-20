#!/bin/bash

# --- Color Definitions ---
GREEN='\033[0;32m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# --- Splash Header ---
echo -e "${BLUE}${BOLD}======================================================================${NC}"
echo -e "${CYAN}${BOLD}       ACADEMIC MINI-PROJECT: SOFT COMPUTING ROAD EXTRACTION${NC}"
echo -e "${CYAN}       Optimization via Genetic Algorithm (GA) Feature Selection${NC}"
echo -e "${BLUE}${BOLD}======================================================================${NC}"
echo ""

# --- 1. Dependency Checks ---
echo -e "${YELLOW}[*] Validating System Dependencies...${NC}"
sleep 0.5
if ! command -v octave &> /dev/null; then
    echo -e "${RED}[✗] Error: GNU Octave is not installed or not in PATH!${NC}"
    echo -e "    Please install octave (e.g., 'sudo apt install octave') to run."
    exit 1
else
    OCT_VER=$(octave --version | head -n 1 | awk '{print $4}')
    echo -e "${GREEN}[✓] GNU Octave installed (Version $OCT_VER).${NC}"
fi

# Octave image package check could be complex, let's assume it's there as it ran earlier.

# --- 2. Dataset Integrity Checks ---
echo -e "${YELLOW}[*] Checking Dataset Integrity...${NC}"
sleep 0.5
if [ ! -d "dataset/images" ] || [ ! -d "dataset/gt" ]; then
    echo -e "${RED}[✗] Error: 'dataset/' directory structure is missing!${NC}"
    exit 1
fi

IMG_COUNT=$(ls -1 dataset/images/*.png 2>/dev/null | wc -l)
GT_COUNT=$(ls -1 dataset/gt/*.png 2>/dev/null | wc -l)

if [ "$IMG_COUNT" -eq 0 ]; then
    echo -e "${RED}[✗] Error: No satellite images found in dataset/images!${NC}"
    exit 1
elif [ "$IMG_COUNT" -ne "$GT_COUNT" ]; then
    echo -e "${YELLOW}[!] Warning: Mismatch between number of raw images ($IMG_COUNT) and ground truths ($GT_COUNT).${NC}"
else
    echo -e "${GREEN}[✓] Dataset verified: $IMG_COUNT images and match ground truths found.${NC}"
fi

# Make sure output dir exists
mkdir -p output
echo -e "${GREEN}[✓] Output directory ready.${NC}"

# --- 3. Execute Pipeline ---
echo ""
echo -e "${YELLOW}${BOLD}[*] Initializing Genetic Algorithm Pipeline...${NC}"
echo -e "${BLUE}----------------------------------------------------------------------${NC}"

# Run Octave securely. The --quiet suppresses octave startup banner.
octave --no-gui --quiet --eval "road_edge_detection"

EXEC_STATUS=$?

echo -e "${BLUE}----------------------------------------------------------------------${NC}"
# --- 4. Final Result Presentation ---
if [ $EXEC_STATUS -eq 0 ]; then
    echo -e "${GREEN}${BOLD}[✓] DEMONSTRATION COMPLETE: Pipeline Executed Successfully!${NC}"
    echo -e "${CYAN}    -> All resulting metrics and overlays have been saved to the 'output/' folder.${NC}"
else
    echo -e "${RED}${BOLD}[✗] SYSTEM HALTED: Pipeline execution failed with an error.${NC}"
fi
echo -e "${BLUE}${BOLD}======================================================================${NC}"
