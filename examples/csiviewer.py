#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import socket
import sys
import argparse

import csiread
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QMutex, Qt, QThread, QTimer, pyqtSlot
from PyQt5.QtWidgets import QApplication, QMenuBar, QVBoxLayout, QWidget
from utils import scidx, phy_ifft, calib

os.environ['QT_SCALE_FACTOR'] = '1'

# Parse CLI arguments to make the script device-agnostic
parser = argparse.ArgumentParser(description="Real-time CSI Viewer using pyqtgraph")
parser.add_argument('device', choices=['Intel', 'Atheros', 'Nexmon'], help='Device chipset type')
parser.add_argument('--port', type=int, default=10011, help='UDP port to listen on')
args = parser.parse_args()

# Dynamically configure csiread utilities based on chosen device
if args.device == 'Intel':
    csidata = csiread.Intel(None, 3, 2)
    BW, NG = 20, 2
    YRange_A, YRange_B, YRange_D = 70, 70, 40
elif args.device == 'Atheros':
    csidata = csiread.Atheros(None, 3, 2)
    BW, NG = 20, 1
    YRange_A, YRange_B, YRange_D = 300, 300, 200
elif args.device == 'Nexmon':
    csidata = csiread.Nexmon(None, '4358', 80)
    BW, NG = 80, 1
    YRange_A, YRange_B, YRange_D = 2000, 2000, 1000

# Leverage csiread.utils to automatically generate the correct physical shapes
S_INDEX = scidx(BW, NG)
SUBCARRIERS_NUM = S_INDEX.size
T = np.r_[:64 * (BW // 20)]

# Plot constraints
PK_COUNT = 800
RX_NUM = 3 if args.device != 'Nexmon' else 1
PK_NUM = 10

# Global Caches for QThread
cache_amptiA = np.zeros([SUBCARRIERS_NUM, PK_COUNT])            # [subcarriers, packets]
cache_amptiB = np.zeros([SUBCARRIERS_NUM, PK_NUM, RX_NUM])      # [subcarriers, packets, Nrx]
cache_phaseC = np.zeros([SUBCARRIERS_NUM, PK_NUM, RX_NUM])      # [subcarriers, packets, Nrx]
cache_cirD = np.zeros([len(T), PK_NUM, RX_NUM])                 # [time(samples), packets, Nrx]

mutex = QMutex()
state = True

class GetDataThread(QThread):
    def __init__(self, parent):
        super(GetDataThread, self).__init__(parent)
        self.running = True

    def stop(self):
        self.running = False
        self.wait()

    def run(self):
        global cache_amptiA, cache_amptiB, cache_phaseC, cache_cirD, mutex, state
        count = 0
        address_des = ('127.0.0.1', args.port)

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(address_des)
            s.settimeout(1/30)
            while self.running:
                try:
                    data, address_src = s.recvfrom(4096)
                except socket.timeout:
                    continue
                
                msg_len = len(data)
                code = csidata.pmsg(data)  
                
                if code == 0xbb:            # Intel
                    csi = csidata.get_scaled_csi_sm(True)
                elif code == 0xff00:        # Atheros
                    csi = csidata.csi
                elif code == 0xf100:        # Nexmon
                    csi = np.fft.fftshift(csidata.csi, axes=1)
                    csi = csi[:, S_INDEX + 32 * (BW // 20), np.newaxis, np.newaxis]
                else:
                    continue

                mutex.lock()
                cache_amptiA[:, :-1] = cache_amptiA[:, 1:]
                cache_amptiB[:, :-1] = cache_amptiB[:, 1:]
                cache_phaseC[:, :-1] = cache_phaseC[:, 1:]
                cache_cirD[:, :-1] = cache_cirD[:, 1:]
                
                cache_amptiA[:, -1] = np.abs(csi[0, :, 0, 0])
                cache_amptiB[:, -1] = np.abs(csi[0, :, :RX_NUM, 0])
                # Safely use csiread utilities
                cache_phaseC[:, -1] = calib(np.unwrap(np.angle(csi), axis=1), S_INDEX)[0, :, :RX_NUM, 0]
                cache_cirD[:, -1] = np.abs(phy_ifft(csi[0, :, :RX_NUM, 0], S_INDEX, axis=0))
                
                state = True
                mutex.unlock()
                count += 1
                if count % 100 == 0:
                    print('received %d bytes [msgcnt=%u]' % (msg_len, count))

class MainWindow(QWidget):
    def __init__(self, parent=None, flags=Qt.WindowFlags()):
        super(MainWindow, self).__init__(parent=parent, flags=flags)
        self.configUI()
        self.configLayout()
        self.show()

    def configUI(self):
        self.setWindowTitle(f"CSIVIEWER - {args.device} ({BW}MHz)")
        self.setWindowFlags(Qt.WindowCloseButtonHint | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint)
        self.resize(800, 450)
        self.setStyleSheet("border:0;background-color:#e8e8e8")

        pg.setConfigOptions(antialias=True, background=(232, 232, 232), foreground=(25, 25, 25))

        self.plot = pg.GraphicsLayoutWidget()
        self.initPlot()

        self.ctrl = QMenuBar(self)
        self.ctrl.addMenu("&File")
        self.ctrl.addMenu("&Edit")
        self.ctrl.addMenu("&Help")
        self.ctrl.setVisible(False)

        self.task = GetDataThread(self)
        self.task.start()

        self.timer = QTimer()
        self.timer.setTimerType(0)
        self.timer.timeout.connect(self.updatePlot)
        self.timer.start(1000//30)

    def configLayout(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.plot)
        layout.addWidget(self.ctrl)

    @staticmethod
    def color_define(index):
        return (int(np.sin(index * (2 * np.pi) / 30 + 2) * 127 + 128),
                int(np.cos(index * (2 * np.pi) / 30 - 1) * 127 + 128),
                int(np.sin(index * (2 * np.pi) / 30 - 2) * 127 + 128),
                127)

    def initPlot(self):
        pk_num = cache_amptiA.shape[1]
        
        # 1. Amplitude Time
        p = self.plot.addPlot(title=f"Amplitude Time (Subcarriers: {SUBCARRIERS_NUM})")
        p.showGrid(x=False, y=True)
        p.setLabel('left', "Amplitude")
        p.setXRange(-int(pk_num/2), int(pk_num/2), padding=0.01)
        p.setYRange(0, YRange_A, padding=0.01)
        self.curvesA = [p.plot(pen=self.color_define(i)) for i in range(SUBCARRIERS_NUM)]
        self.X = np.linspace(-int(pk_num/2), int(pk_num/2), pk_num)

        # 2. CFR 
        p2 = self.plot.addPlot(title=f"CFR")
        p2.showGrid(x=False, y=True)
        p2.setLabel('left', "Amplitude")
        p2.setXRange(S_INDEX[0] - 2, S_INDEX[-1] + 2, padding=0.01)
        p2.setYRange(0, YRange_B, padding=0.01)
        self.curvesB = [p2.plot(pen=self.color_define(i)) for i in range(PK_NUM*RX_NUM)]

        self.plot.nextRow()
        
        # 3. Phase
        p3 = self.plot.addPlot(title=f"Phase")
        p3.showGrid(x=False, y=True)
        p3.setLabel('left', "Phase")
        p3.setXRange(S_INDEX[0] - 2, S_INDEX[-1] + 2, padding=0.01)
        p3.setYRange(-np.pi * 2, np.pi * 2, padding=0.01)
        self.curvesC = [p3.plot(pen=self.color_define(i)) for i in range(PK_NUM*RX_NUM)]

        # 4. CIR
        p4 = self.plot.addPlot(title=f"CIR")
        p4.showGrid(x=False, y=True)
        p4.setLabel('left', "Amplitude")
        p4.setXRange(T[0] - 2, T[-1] + 2, padding=0.01)
        p4.setYRange(0, YRange_D, padding=0.01)
        self.curvesD = [p4.plot(pen=self.color_define(i)) for i in range(PK_NUM*RX_NUM)]

    @pyqtSlot()
    def updatePlot(self):
        global cache_amptiA, cache_amptiB, cache_phaseC, cache_cirD, mutex, state
        mutex.lock()
        if state:
            for i in range(SUBCARRIERS_NUM):
                self.curvesA[i].setData(self.X, cache_amptiA[i])
            for i in range(PK_NUM*RX_NUM):
                I_PK, I_RX = np.divmod(i, PK_NUM)
                self.curvesB[i].setData(S_INDEX, cache_amptiB[:, I_RX, I_PK])
                self.curvesC[i].setData(S_INDEX, cache_phaseC[:, I_RX, I_PK])
                self.curvesD[i].setData(T, cache_cirD[:, I_RX, I_PK])
            state = False
        mutex.unlock()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_F11:
            self.setWindowState(self.windowState() ^ Qt.WindowFullScreen)
        if event.key() == Qt.Key_F1:
            self.ctrl.setVisible(not self.ctrl.isVisible())
        event.accept()

    def closeEvent(self, event):
        self.timer.stop()
        self.task.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MainWindow()
    sys.exit(app.exec_())