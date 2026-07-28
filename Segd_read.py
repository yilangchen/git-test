#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SEGD seismic data parsing tool - Corrected version
Usage: Modify the file path at the end and run python run_parser.py
"""

import struct
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime


class SEGDTool:
    def __init__(self):
        # Structural constants (based on user code)
        self.VOL_HDR_SIZE = 4448
        self.TR_HDR_SIZE = 436
        self.TR_TOTAL_SIZE = 12440
        self.TR_DATA_SIZE = 12004

    @staticmethod
    def bcd_to_int(bcd_bytes):
        """Convert BCD bytes to integer"""
        res = 0
        for b in bcd_bytes:
            res = res * 100 + ((b >> 4) & 0x0F) * 10 + (b & 0x0F)
        return res

    def _parse_header(self, content):
        """Parse volume header FFID and coordinates"""
        try:
            # 1. Corrected FFID reading logic
            ffid_bytes = content[0:2]
            if ffid_bytes == b'\xff\xff':
                # Extended mode: read 3 bytes binary from byte 32
                b1, b2, b3 = struct.unpack('>BBB', content[32:35])
                ffid = (b1 << 16) | (b2 << 8) | b3
            else:
                # Standard mode: BCD parsing
                ffid = self.bcd_to_int(ffid_bytes)

            # 2. Read other coordinate info (preserving original offsets)
            return {
                'ffid': ffid,
                'sx': struct.unpack('>d', content[448:456])[0],
                'sy': struct.unpack('>d', content[456:464])[0],
                'shot_line': struct.unpack('>H', content[516:518])[0],
                'shot_point': struct.unpack('>H', content[521:523])[0],
            }
        except Exception as e:
            print(f"Failed to parse header info: {e}")
            return None

    def process(self, input_file):
        """Main processing flow"""
        path = Path(input_file)
        if not path.exists():
            print(f"Error: File not found {input_file}")
            return

        print(f"Processing: {path.name} ...")

        with open(path, 'rb') as f:
            content = f.read()

        shot_info = self._parse_header(content)
        if not shot_info: return

        # Parse trace data
        total_traces = (len(content) - self.VOL_HDR_SIZE) // self.TR_TOTAL_SIZE
        traces = []
        for i in range(total_traces):
            start = self.VOL_HDR_SIZE + i * self.TR_TOTAL_SIZE
            try:
                # Trace header parsing
                rec_line = struct.unpack('>H', content[start + 31: start + 33])[0]
                rec_point = struct.unpack('>H', content[start + 36: start + 38])[0]

                # RMS calculation
                data_start = start + self.TR_HDR_SIZE
                data_end = data_start + self.TR_DATA_SIZE
                data = np.frombuffer(content[data_start:data_end], dtype='>f4')
                rms = np.sqrt(np.mean(np.square(data.astype(np.float64))))

                traces.append({
                    'FFID': shot_info['ffid'],
                    'Trace': i + 1,
                    'Line': rec_line,
                    'Point': rec_point,
                    'RMS': rms
                })
            except:
                continue

        # Output results
        df = pd.DataFrame(traces)
        output_name = f"Result_{path.stem}.txt"

        with open(output_name, 'w', encoding='utf-8') as f:
            f.write(f"SEGD Parse Report\nFFID: {shot_info['ffid']}\n")
            f.write(f"Shot coordinates: ({shot_info['sx']}, {shot_info['sy']})\n")
            f.write("-" * 50 + "\n")
            f.write(df.to_string(index=False))

        print(f"Parsing complete! FFID: {shot_info['ffid']}, Total traces: {len(df)}")
        print(f"Results saved to: {output_name}")


if __name__ == "__main__":
    parser = SEGDTool()

    # === Modify your file path here ===
    file_path = "D://Python//SEGD//0556400000059.segd"

    # Command line support if available
    import sys

    if len(sys.argv) > 1:
        file_path = sys.argv[1]

    parser.process(file_path)
