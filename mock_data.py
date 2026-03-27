# 通用需求库 — 标准需求数据
# 基于禾赛真实需求样本构造（含脱敏扩展数据）

STANDARD_REQUIREMENTS = [
    {
        "id": "R-TCP-001",
        "title": "TCP 超时重传指数退避算法",
        "description": "以太网节点必须支持TCP超时重传的指数退避算法。SYN与非SYN报文在初始阶段的重传间隔应从一个基础超时时间开始，每次重传按指数倍增加，直到达到允许的最大重传时间上限。重传时间区间为[100ms,1500ms]，默认设置为400ms。",
        "structured_fields": "协议层=TCP；模块=超时重传；对象=以太网节点；参数类型=时间间隔；约束级别=必须",
    },
    {
        "id": "R-TCP-002",
        "title": "TCP 超时重传固定重试算法",
        "description": "以太网节点应支持固定重传超时算法，SYN与非SYN报文在每次重传时使用固定的重传时间间隔，直至达到最大重传次数或最大重传时间。",
        "structured_fields": "协议层=TCP；模块=超时重传；对象=以太网节点；参数类型=时间间隔；约束级别=建议",
    },
    {
        "id": "R-TCP-003",
        "title": "TCP 超时重传时间上限与容差",
        "description": "无论采用哪种超时重传算法，TCP重传的最大时间不得超过10MSL，所有相关时间参数的实现误差不应超过目标值的±30%。",
        "structured_fields": "协议层=TCP；模块=超时重传；对象=以太网节点；参数类型=时间上限；约束级别=必须",
    },
    {
        "id": "R-TCP-004",
        "title": "TCP MSS 配置",
        "description": "以太网节点在建立TCP连接时必须使用MSS选项，默认对外通告的MSS值应配置为2460字节。",
        "structured_fields": "协议层=TCP；模块=MSS；对象=以太网节点；参数类型=报文长度/MSS；约束级别=必须",
    },
    {
        "id": "R-TCP-005",
        "title": "TCP 接收窗口与 MSS 的协同（建议）",
        "description": "当实际接收窗口小于本端MSS值时，推荐实现为对端通告的窗口值为0，以避免碎片化数据传输和不必要的小报文。",
        "structured_fields": "协议层=TCP；模块=接收窗口管理；对象=以太网节点；参数类型=窗口策略；约束级别=建议",
    },
    {
        "id": "R-TCP-006",
        "title": "TCP 时间戳偏移量配置",
        "description": "当启用TCP Timestamps选项时，每次上电启动后应为TS Value引入一个随机生成的时间偏移量，在本次上电周期内保持不变，以增强安全性和鲁棒性。",
        "structured_fields": "协议层=TCP；模块=Timestamps；对象=以太网节点；参数类型=时间偏移；约束级别=必须",
    },
    {
        "id": "R-TCP-007",
        "title": "NAT 场景下的 TCP 时间戳与快速回收配置",
        "description": "对于NAT设备，如果开启了TCP Timestamps选项，则不应再开启TCP快速回收功能（即关闭tcp_tw_recycle），以避免连接异常。",
        "structured_fields": "协议层=TCP；模块=Timestamps/NAT；对象=NAT设备；参数类型=功能开关；约束级别=必须",
    },
    # 扩展的模拟数据 - 其他协议和场景
    {
        "id": "R-ETH-001",
        "title": "以太网链路层帧长配置",
        "description": "所有以太网节点的链路层帧长度应支持标准以太网帧（64-1518字节）和Jumbo Frame（最大9000字节）。默认配置为标准帧。",
        "structured_fields": "协议层=ETH；模块=帧配置；对象=以太网节点；参数类型=帧长度；约束级别=必须",
    },
    {
        "id": "R-ETH-002",
        "title": "VLAN 标签处理",
        "description": "以太网交换节点必须支持802.1Q VLAN标签的插入、删除和透传。VLAN ID范围为1-4094，默认VLAN为1。",
        "structured_fields": "协议层=ETH；模块=VLAN；对象=交换节点；参数类型=标签处理；约束级别=必须",
    },
    {
        "id": "R-UDP-001",
        "title": "UDP 校验和配置",
        "description": "所有以太网节点在发送UDP报文时必须计算并填充UDP校验和字段。接收端必须验证校验和，校验失败的报文应丢弃。",
        "structured_fields": "协议层=UDP；模块=校验和；对象=以太网节点；参数类型=校验策略；约束级别=必须",
    },
    {
        "id": "R-UDP-002",
        "title": "UDP 报文大小限制",
        "description": "UDP报文有效载荷不应超过1472字节（基于MTU 1500），以避免IP层分片。对于需要传输大数据量的场景，建议使用TCP或应用层分片机制。",
        "structured_fields": "协议层=UDP；模块=报文大小；对象=以太网节点；参数类型=载荷大小；约束级别=建议",
    },
    {
        "id": "R-IP-001",
        "title": "IP 分片与重组",
        "description": "所有以太网节点必须支持IP分片的接收和重组。发送端应尽量避免IP分片，推荐使用Path MTU Discovery机制。分片重组超时时间为15秒。",
        "structured_fields": "协议层=IP；模块=分片重组；对象=以太网节点；参数类型=超时时间；约束级别=必须",
    },
    {
        "id": "R-IP-002",
        "title": "IP TTL 配置",
        "description": "以太网节点发送IP报文时，TTL初始值应设置为64。路由节点每转发一次应将TTL减1，TTL为0时丢弃报文并回复ICMP超时消息。",
        "structured_fields": "协议层=IP；模块=TTL；对象=以太网节点；参数类型=生存时间；约束级别=必须",
    },
    {
        "id": "R-ARP-001",
        "title": "ARP 缓存老化时间",
        "description": "以太网节点的ARP缓存条目老化时间应设置为20分钟。老化后应重新发起ARP请求以更新映射关系。ARP缓存表容量不应小于256条。",
        "structured_fields": "协议层=ARP；模块=缓存管理；对象=以太网节点；参数类型=老化时间；约束级别=必须",
    },
    {
        "id": "R-ICMP-001",
        "title": "ICMP Echo 响应",
        "description": "所有以太网节点必须响应ICMP Echo Request（Ping请求），响应时间不超过100ms。节点应支持配置是否启用ICMP响应功能。",
        "structured_fields": "协议层=ICMP；模块=Echo；对象=以太网节点；参数类型=响应时间；约束级别=必须",
    },
    {
        "id": "R-SEC-001",
        "title": "TLS 版本要求",
        "description": "所有需要加密通信的以太网节点必须支持TLS 1.2及以上版本。不得使用SSL 3.0、TLS 1.0和TLS 1.1。推荐优先使用TLS 1.3。",
        "structured_fields": "协议层=TLS；模块=版本管理；对象=以太网节点；参数类型=协议版本；约束级别=必须",
    },
    {
        "id": "R-SEC-002",
        "title": "证书管理",
        "description": "以太网节点应支持X.509证书的存储和验证。证书链深度不超过5层。证书过期前30天应触发告警。支持CRL和OCSP在线验证。",
        "structured_fields": "协议层=TLS；模块=证书；对象=以太网节点；参数类型=证书管理；约束级别=必须",
    },
    {
        "id": "R-DIAG-001",
        "title": "UDS 诊断会话管理",
        "description": "车载以太网节点必须支持UDS（ISO 14229）诊断协议。默认会话、编程会话和扩展会话之间的切换应在50ms内完成。S3Server超时时间为5秒。",
        "structured_fields": "协议层=UDS；模块=会话管理；对象=车载节点；参数类型=超时时间；约束级别=必须",
    },
    {
        "id": "R-DIAG-002",
        "title": "DoIP 诊断通信",
        "description": "车载以太网节点应支持DoIP（ISO 13400）协议进行诊断通信。DoIP端口为13400，TCP连接建立超时为2秒，车辆发现协议使用UDP广播。",
        "structured_fields": "协议层=DoIP；模块=诊断通信；对象=车载节点；参数类型=端口/超时；约束级别=必须",
    },
    {
        "id": "R-SOMEIP-001",
        "title": "SOME/IP 服务发现",
        "description": "车载以太网节点应支持SOME/IP-SD（Service Discovery）协议。服务发现使用UDP多播，端口30490，初始延迟为[0ms, 500ms]随机值。",
        "structured_fields": "协议层=SOME/IP；模块=服务发现；对象=车载节点；参数类型=端口/延迟；约束级别=必须",
    },
    # ---- 文件大小规则（用于调教演示） ----
    {
        "id": "R-FILE-001",
        "title": "文件大小限制（字节）",
        "description": "文件大小：<=1450；单位：字节",
        "structured_fields": "模块=文件管理；参数类型=文件大小；单位=字节；约束级别=必须",
    },
    {
        "id": "R-FILE-002",
        "title": "文件大小限制（KB）",
        "description": "文件大小：小于等于1450；单位：kb",
        "structured_fields": "模块=文件管理；参数类型=文件大小；单位=kb；约束级别=必须",
    },
]

# 用于demo的测试新需求
SAMPLE_NEW_REQUIREMENT = """ETXXM-2239 - 超时重传
以太网节点必须优先使用指数退避算法。
对于指数退避算法，SYN和非SYN报文的初始重传时间区间为[100ms,1200ms]，默认设置为300ms。
对于固定重传算法，SYN和非SYN报文的初始重传时间区间为[200ms,1300ms]，默认设置为900ms。
无论何种超时重传算法，最大重传时间应不超过10MSL。时间参数容差不超过±30%。
TCP OptionMSS Option所有以太网节点必须在建立 TCP 连接时使用 MSS 选项，MSS 必须设为 2460 字节。
对于所有以太网节点，建议实现：如果接收窗口实际值小于 MSS，通告的窗口值为 0。
Timestamps Option如果使用TCP Timestamps Option，必须为TS Value添加偏移量。
每次上电开机后，必须使用一个随机值作为时间偏移量，该偏移量在一个上电循环中保持不变。
对于 NAT设备，如果开启了 TCP Timestamps 选项，则不应再开启 TCP 快速回收功能，即关闭tcp_tw_recycle"""
