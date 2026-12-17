"""CPU-only validation of camera metadata; no GPU/runtime dependency."""
import sys, struct, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from launch import FrameStream

class CameraWire(unittest.TestCase):
    def test_camera_header(self):
        packet=bytearray(62)
        packet[:4]=b"FLN3"
        struct.pack_into("<HHBB",packet,16,1,1,0,95)
        struct.pack_into("<fff",packet,46,5.,2.,4.)
        self.assertEqual(FrameStream.validate_native_frame(packet),0)
        with self.assertRaises(ValueError):FrameStream.validate_native_frame(packet[:57])
        struct.pack_into("<f",packet,54,float("nan"))
        with self.assertRaises(ValueError):FrameStream.validate_native_frame(packet)
        struct.pack_into("<f",packet,54,251.)
        with self.assertRaises(ValueError):FrameStream.validate_native_frame(packet)

if __name__=="__main__":unittest.main()
