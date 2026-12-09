import math,time
from pyb import UART

# 常量定义
PI =  3.14159265358979323846
DEG2RAD = lambda x: x * PI / 180.0
RAD2DEG = lambda x: x * 180.0 / PI

# 机械臂参数（改进DH表）
dh_params = [
    {'a': 0.0, 'alpha': 0.0, 'd': 119.0, 'theta': 0.0},   # J1
    {'a': 35.0, 'alpha': -90.0, 'd': 0.0, 'theta': 0.0},  # J2
    {'a': 130.0, 'alpha': 0.0, 'd': 0.0, 'theta': 90.0},  # J3
    {'a': 45.0, 'alpha': -90.0, 'd': 130.0, 'theta': 0.0}, # J4
    {'a': 0.0, 'alpha': 90.0, 'd': 0.0, 'theta': 0.0},    # J5
    {'a': 0.0, 'alpha': -90.0, 'd': 170.0, 'theta': 0.0}   # J6
]

# 关节限位（度）
joint_limits = [
    [-180, 180],
    [-180, 180],
    [-180, 180],
    [-180, 180],
    [-180, 180],
    [-180, 180]
]

class Kin():

    def __init__(self,img_ang = 0,x_ang = 0):
        self.uart = UART(3,115200)   #设置串口波特率，与stm32一致
        self.uart.init(115200, bits=8, parity=None, stop=1 )
        self.img_ang = img_ang
        self.x_ang = x_ang

    def set_ang(self,img_ang = 0,x_ang = 0):
        self.img_ang = img_ang
        self.x_ang = x_ang

    def send_str(self,cmd:str):
        # Servo horn recalibration: S1 +161 us, S2 -530 us.
        parts = cmd.split("#")
        offsets = {"001P": 161, "002P": -530}
        for index in range(1, len(parts)):
            part = parts[index]
            offset = offsets.get(part[:4])
            if offset is not None:
                end = part.index("T", 4)
                pwm = int(part[4:end]) + offset
                parts[index] = part[:4] + "{:04d}".format(pwm) + part[end:]
        self.uart.write("#".join(parts))

    def analy(self,pose):
        """逆运动学求解（适配OpenMV MicroPython）
        输入: pose = {'x':x, 'y':y, 'z':z, 'roll':roll, 'pitch':pitch, 'yaw':yaw}
        输出: (status, angles)
            status: 0=成功, 1=不可达, 2=超限
            angles: [θ1,θ2,θ3,θ4,θ5,θ6]（度）
        """
        angles = [0.0] * 6

        # 1. 欧拉角 → 旋转矩阵
        roll, pitch, yaw = DEG2RAD(pose['roll']), DEG2RAD(pose['pitch']), DEG2RAD(pose['yaw'])
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)

        R = [
            [cy*cp,      cy*sp*sr - sy*cr,     cy*sp*cr + sy*sr],
            [sy*cp,      sy*sp*sr + cy*cr,     sy*sp*cr - cy*sr],
            [-sp,        cp*sr,                cp*cr          ]
        ]

        # 2. 计算腕部中心
        tool_length = dh_params[5]['d']
        wx = pose['x'] - tool_length * R[2][2]
        wy = pose['y'] - tool_length * R[1][2]
        wz = pose['z'] - tool_length * R[0][2]

        # 3. 求 θ1
        theta1 = math.atan2(wy, wx)

        # 4. 求 θ3
        a2, a3 = dh_params[2]['a'], dh_params[3]['d']
        d1, d4 = dh_params[0]['d'], dh_params[3]['a']
        aa2 = math.sqrt(a3**2 + d4**2)

        r_proj = math.sqrt(wx**2 + wy**2) - dh_params[1]['a']
        h_proj = wz - d1

        cos_theta33 = (r_proj**2 + h_proj**2 - a2**2 - aa2**2) / (2 * a2 * aa2)
        if abs(cos_theta33) > 1.0:
            return 1, None

        theta33 = -math.atan2(math.sqrt(1 - cos_theta33**2), cos_theta33)
        theta3_ab = math.atan2(a3, d4)
        theta3 = theta33 + theta3_ab

        # 5. 求 θ2
        gamma = math.atan2(r_proj, h_proj)
        beta = math.atan2(aa2 * math.sin(theta33), a2 + aa2 * math.cos(theta33))
        theta2 = gamma + beta

        # 6. 计算 R03
        c1, s1 = math.cos(theta1), math.sin(theta1)
        c23, s23 = math.cos(theta2 + theta3), math.sin(theta2 + theta3)

        R03 = [
            [c1*c23,   -c1*s23,    s1],
            [s1*c23,   -s1*s23,   -c1],
            [s23,       c23,       0 ]
        ]

        # 7. 计算 R36 = R03^T * R
        R36 = [[0]*3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    R36[i][j] += R03[k][i] * R[k][j]

        # 8. 简化求 θ4,θ5,θ6
        theta4 = 0.0
        theta5 = PI - (theta2 - theta33 + math.atan2(d4, a3))
        theta6 = 0.0

        # 9. 弧度转角度
        angles[0] = RAD2DEG(theta1)
        angles[1] = RAD2DEG(theta2)
        angles[2] = RAD2DEG(theta3)
        angles[3] = RAD2DEG(theta4)
        angles[4] = RAD2DEG(theta5) - 90.0 + self.img_ang  # 补偿90°
        angles[5] = RAD2DEG(theta6)

        # 10. 关节限位检查
        for i in range(6):
            if not (joint_limits[i][0] <= angles[i] <= joint_limits[i][1]):
                # print(i)
                return 2, None
        return 0, angles

    def move(self,x:float,y:float,z:float,time:int)->int:
        # target_pose = {'x':150, 'y':0, 'z':100, 'roll':0, 'pitch':-90, 'yaw':0}
        ret, angles = self.analy({'x':x, 'y':y, 'z':z, 'roll':0, 'pitch':-90, 'yaw':0})
        pwm_value = [0, 0, 0, 0, 0, 0]
        if ret == 0:
            # print("逆运动学求解成功！关节角度：")
            # for i in range(6):
            #     print(f"θ{i+1}: {angles[i]:.2f}°")

            pwm_value[0] = 1500 + self.x_ang + angles[0] * 2000 / 270;
            pwm_value[1] = 1500 + angles[1] * 2000 / 270;
            pwm_value[2] = 1500 - angles[2] * 2000 / 270;
            pwm_value[3] = 1500 + angles[4] * 2000 / 270;

            self.send_str("{{#000P{:0>4d}T{:0>4d}!#001P{:0>4d}T{:0>4d}!#002P{:0>4d}T{:0>4d}!#003P{:0>4d}T{:0>4d}!}}\n"
            .format(int(pwm_value[0]),int(time),int(pwm_value[1]),int(time),int(pwm_value[2]),int(time),int(pwm_value[3]),int(time)))

        else:

            print(f"求解失败，错误码: {ret}")
        return ret


# 示例使用
if __name__ == "__main__":
    kin = Kin(0)
    kin.send_str("{#005P1650T1000!}")#机械爪抓取物块
    time.sleep_ms(2000)
    print("123")

    kin.move(100,180,10,1000)
    time.sleep_ms(3000)
    kin.move(0,180,10,1000)
    time.sleep_ms(3000)
    kin.move(-60,180,10,1000)
    time.sleep_ms(3000)
    while(1):
        pass
