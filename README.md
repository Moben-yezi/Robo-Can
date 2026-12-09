# Robo-Can

OpenMV H7 Plus 机械臂程序，用 FOMO 识别垃圾，自动扫描、对准、夹取和放置。

把 `main.py`、`Kinematics.py`、`trash.tflite`、`trash.txt` 放到相机根目录，上电自动运行。使用 OpenMV 4.5.9，也可以在 IDE 中手动启动。

当前标定（µs）

- S0 扫描范围 `1485–1700`，基准偏移 `−650`。
- S1 补偿 `+161`，S2 补偿 `−530`。
- S2 扫描输出 `1000`，放置输出 `570`。

夹取落点还有些偏，后续继续标定。这份代码是 2026-12-09 最后写入并校验的版本，导出时设备未连接。

早期代码保存在 [纯灰度版](versions/grayscale) 和 [背景色差版](versions/background-color)，各自附有说明。暂未找到机械臂相机采集的垃圾图片。
