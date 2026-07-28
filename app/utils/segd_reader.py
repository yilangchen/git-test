"""SEG-D format seismic data parser"""

import struct
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple


class SEGDParser:
    """
    SEG-D seismic data format parser (based on corrected implementation)

    Format assumptions:
    - Volume header: 4448 bytes
    - Trace header: 436 bytes
    - Total per trace: 12440 bytes (header + data)
    - Trace data size: 12004 bytes (3001 float32 samples)
    - Byte order: Big-Endian (>f4)
    - BCD encoded FFID
    """

    VOL_HDR_SIZE = 4448
    TR_HDR_SIZE = 436
    TR_TOTAL_SIZE = 12440
    TR_DATA_SIZE = 12004

    @staticmethod
    def bcd_to_int(bcd_bytes: bytes) -> int:
        """BCD encoded bytes → integer"""
        res = 0
        for b in bcd_bytes:
            res = res * 100 + ((b >> 4) & 0x0F) * 10 + (b & 0x0F)
        return res

    @staticmethod
    def ieee_to_float4(data: bytes) -> np.ndarray:
        """Big-endian 4-byte IEEE float → numpy array"""
        return np.frombuffer(data, dtype='>f4')

    def parse_volume_header(self, content: bytes) -> Optional[Dict]:
        """
        Parse volume header information

        Parameters
        ----------
        content : bytes
            Full SEG-D file content

        Returns
        -------
        info : dict containing ffid, sx, sy, shot_line, shot_point, scan_type, etc.
        """
        if len(content) < self.VOL_HDR_SIZE:
            return None

        try:
            # FFID
            ffid_bytes = content[0:2]
            if ffid_bytes == b'\xff\xff':
                # Extended mode: 3 bytes binary starting at byte 32
                b1, b2, b3 = struct.unpack('>BBB', content[32:35])
                ffid = (b1 << 16) | (b2 << 8) | b3
            else:
                ffid = self.bcd_to_int(ffid_bytes)

            info = {
                'ffid': ffid,
                'sx': struct.unpack('>d', content[448:456])[0],    # Source X
                'sy': struct.unpack('>d', content[456:464])[0],    # Source Y
                'shot_line': struct.unpack('>H', content[516:518])[0],
                'shot_point': struct.unpack('>H', content[521:523])[0],
            }

            # Try reading format info (byte 25: scan type)
            info['scan_type'] = content[24] if len(content) > 24 else 0
            # Samples per trace (bytes 19-20)
            if len(content) > 20:
                samples_per_trace = struct.unpack('>H', content[18:20])[0]
                info['samples_per_trace'] = samples_per_trace
            else:
                info['samples_per_trace'] = 3001  # Default

            return info

        except Exception as e:
            raise ValueError(f"Failed to parse volume header: {e}")

    def parse_trace_header(self, content: bytes, trace_start: int) -> Dict:
        """
        Parse a single trace header

        Parameters
        ----------
        content : bytes
        trace_start : int  Trace start offset (volume header + trace_num × TR_TOTAL_SIZE)

        Returns
        -------
        trace_info : dict
        """
        start = trace_start
        return {
            'rec_line': struct.unpack('>H', content[start + 31: start + 33])[0],
            'rec_point': struct.unpack('>H', content[start + 36: start + 38])[0],
        }

    def read_trace_data(self, content: bytes, trace_start: int) -> np.ndarray:
        """
        Read one trace's data (3001 float32 samples)

        Returns
        -------
        trace_data : ndarray, shape (3001,)
        """
        data_start = trace_start + self.TR_HDR_SIZE
        data_end = data_start + self.TR_DATA_SIZE
        return self.ieee_to_float4(content[data_start:data_end])

    def parse_file(self, file_path: str) -> Dict:
        """
        Parse a full SEG-D file

        Parameters
        ----------
        file_path : str

        Returns
        -------
        result : dict containing:
            - 'header': volume header info
            - 'data': ndarray shape (n_traces, 3001)  raw trace data
            - 'trace_headers': list of trace headers
            - 'n_traces': number of traces
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"SEG-D file not found: {file_path}")

        with open(path, 'rb') as f:
            content = f.read()

        # Parse volume header
        header = self.parse_volume_header(content)
        if header is None:
            raise ValueError("Cannot parse volume header")

        # Calculate number of traces
        total_size = len(content)
        data_bytes = total_size - self.VOL_HDR_SIZE
        n_traces = data_bytes // self.TR_TOTAL_SIZE

        if n_traces <= 0:
            raise ValueError(f"Data area cannot hold any traces ({data_bytes} bytes)")

        # Actual samples per trace determined by trace data size (some SEG-D headers have samples_per_trace=0)
        n_samples = self.TR_DATA_SIZE // 4  # 12004 / 4 = 3001
        data = np.zeros((n_traces, n_samples), dtype=np.float32)
        trace_headers = []

        for i in range(n_traces):
            start = self.VOL_HDR_SIZE + i * self.TR_TOTAL_SIZE
            th = self.parse_trace_header(content, start)
            trace_headers.append(th)
            data[i, :] = self.read_trace_data(content, start)

        return {
            'header': header,
            'data': data,                      # (n_traces, 3001)
            'trace_headers': trace_headers,
            'n_traces': n_traces,
            'filename': path.name,
        }


class SEGDBatchReader:
    """
    Batch read SEG-D folder, assemble into 3D volume
    (each .segd file = one shot)
    """

    @staticmethod
    def scan_directory(directory: str, extension: str = ".segd") -> List[Path]:
        """Scan directory for all SEG-D files"""
        return sorted(Path(directory).glob(f"*{extension}"))

    @staticmethod
    def read_all(file_paths: List[str],
                 target_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        Read multiple SEG-D files and combine into 3D shot volume

        Parameters
        ----------
        file_paths : list of str
        target_samples : int
            Target time samples (truncate or zero-pad to uniform length)

        Returns
        -------
        shots : ndarray, shape (n_files, target_samples, n_traces_max)
        ffids : ndarray, shape (n_files,)
        headers : list of dict
        """
        parser = SEGDParser()
        shot_list = []
        ffid_list = []
        header_list = []
        max_traces = 0

        for fp in file_paths:
            result = parser.parse_file(fp)
            data = result['data']  # (n_traces, 3001)
            n_tr, n_samp = data.shape

            # Truncate or zero-pad to target_samples
            if n_samp > target_samples:
                data = data[:, :target_samples]
            elif n_samp < target_samples:
                pad = np.zeros((n_tr, target_samples - n_samp), dtype=np.float32)
                data = np.concatenate([data, pad], axis=1)

            # Transpose to (target_samples, n_traces)
            shot = data.T  # (target_samples, n_traces)

            shot_list.append(shot)
            ffid_list.append(result['header']['ffid'])
            header_list.append(result['header'])
            max_traces = max(max_traces, n_tr)

        # Unify trace count (shorter traces padded with zeros on the right)
        n_shots = len(shot_list)
        shots_uniform = np.zeros((n_shots, target_samples, max_traces),
                                 dtype=np.float32)
        for i, s in enumerate(shot_list):
            n_tr = s.shape[1]
            shots_uniform[i, :, :n_tr] = s

        return shots_uniform, np.array(ffid_list), header_list
