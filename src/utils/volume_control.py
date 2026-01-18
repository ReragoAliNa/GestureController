from ctypes import cast, POINTER
import ctypes
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import math
import comtypes

class VolumeController:
    def __init__(self):
        self.volume = None
        self.min_vol = 0
        self.max_vol = 0
        self.vol_range = 0
        self._initialize_volume_interface()

    def _initialize_volume_interface(self):
        try:
            devices = AudioUtilities.GetSpeakers()
            interface = devices.EndpointVolume
            self.volume = interface
            
            # Get volume range
            vol_range = self.volume.GetVolumeRange()
            self.min_vol = vol_range[0]
            self.max_vol = vol_range[1]
            self.vol_range = self.max_vol - self.min_vol
            print("Volume interface initialized successfully.")
        except Exception as e:
            print(f"Failed to initialize volume interface: {e}")
            self.volume = None

    def set_volume(self, volume_level):
        """
        Sets the master volume level.
        :param volume_level: Float value for volume (in dB usually, or mapped range)
        """
        if self.volume:
            try:
                # Clamp value to safe range
                level = max(self.min_vol, min(volume_level, self.max_vol))
                self.volume.SetMasterVolumeLevel(level, None)
                
                # Trigger Windows OSD by toggling volume up/down
                # This is a hack because SetMasterVolumeLevel doesn't trigger OSD natively
                VK_VOLUME_UP = 0xAF
                VK_VOLUME_DOWN = 0xAE
                KEYEVENTF_KEYUP = 0x0002
                
                # Pivot: Bump UP then DOWN to show OSD without changing net volume
                ctypes.windll.user32.keybd_event(VK_VOLUME_UP, 0, 0, 0)
                ctypes.windll.user32.keybd_event(VK_VOLUME_UP, 0, KEYEVENTF_KEYUP, 0)
                ctypes.windll.user32.keybd_event(VK_VOLUME_DOWN, 0, 0, 0)
                ctypes.windll.user32.keybd_event(VK_VOLUME_DOWN, 0, KEYEVENTF_KEYUP, 0)
                
            except Exception as e:
                pass # Suppress rapid-fire errors during loops

    def get_volume_range(self):
        return self.min_vol, self.max_vol
