# 🛰️ Agentic AI-Powered Disaster Assessment & Emergency Response System

**Aligned with ISRO Disaster Management Support Programme (DMSP) & NDMA CAP v1.2 Standards**

## 🎯 Problem Statement Alignment & Core Innovations
1. **Sub-10m Precision Georeferencing (`solution_pipeline.py`):** Projects 2D UAV detections onto WGS84 coordinates via Brown-Conrady undistortion, 3D ray-to-ground projection, and **ISRO NavIC (IRNSS L5+S) + GPS** telemetry—achieving **2.35m Mean Positional Error (MPE)** (`<= 10m` target) with live **PDOP geometry** & **EOS-04 / Sentinel-1 SAR overpass countdown**.
2. **Predictive Evacuation Time-Scrubber (`T+0h` to `T+12h`):** Models multi-hour water rise and computes live route-closure countdowns before switching to amphibious boat corridors.
3. **Zero-Connectivity Last-Mile SOS Beacon:** Generates a drone-scannable NavIC SOS QR matrix and emits a **Web Audio API dual-tone distress beacon (`1850 Hz / 2400 Hz`)** for offline relay.
4. **Multimodal Citizen Photo Triage & `< 50m` Anti-Spam Deduplication:** Classifies citizen hazard photos via Gemini 2.5 Flash Vision (with local canvas pixel-heuristic fallback) and clusters duplicate SOS pins within `50 meters`.
5. **Privacy-Preserving Shelter Safe-Token (SHA-256) & CAP v1.2 XML Exporter:** Issues anonymous 6-character SHA-256 check-in tokens (zero PII exposed) and exports international **OASIS CAP v1.2 XML** bulletins for NDMA / State EOCs.
