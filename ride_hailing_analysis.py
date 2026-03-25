# -*- coding: utf-8 -*-
"""
城市一周网约车出行数据分析
基于Python + Pandas + Matplotlib技术栈
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
import random
from datetime import datetime, timedelta

# ==================== 中文显示支持 ====================
# 配置中文字体（支持Windows系统）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ==================== 1. 生成模拟数据 ====================
def generate_simulation_data(days=7, orders_per_day=1000):
    """
    生成一周的网约车模拟数据
    :param days: 天数
    :param orders_per_day: 每天订单数
    """
    regions = ['朝阳区', '海淀区', '东城区', '西城区', '丰台区', 
               '通州区', '大兴区', '昌平区', '顺义区', '房山区']
    
    order_ids = []
    start_regions = []
    end_regions = []
    durations = []
    fares = []
    travel_times = []
    
    base_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=days)
    
    for day in range(days):
        for _ in range(orders_per_day):
            # 订单ID
            order_id = f'ORD{day:02d}{random.randint(1, 99999):05d}'
            order_ids.append(order_id)
            
            # 起点和终点区域
            start_region = random.choice(regions)
            end_region = random.choice(regions)
            # 确保起点和终点不同
            while end_region == start_region:
                end_region = random.choice(regions)
            start_regions.append(start_region)
            end_regions.append(end_region)
            
            # 出行时长（加入异常值用于测试过滤）
            if random.random() < 0.05:  # 5%异常数据
                duration = random.choice([random.randint(0, 2), random.randint(120, 300)])
            else:
                # 高峰时段时长较长
                hour = random.randint(0, 23)
                if 7 <= hour <= 9 or 17 <= hour <= 19:
                    duration = random.randint(20, 60)
                else:
                    duration = random.randint(10, 45)
            durations.append(duration)
            
            # 车费（与时长正相关）
            base_fare = 13  # 起步价
            fare = base_fare + duration * 2.5 + random.uniform(-5, 10)
            fares.append(round(fare, 2))
            
            # 出行时间（模拟高峰时段订单更多）
            hour_weights = [1]*6 + [3]*2 + [2]*8 + [4]*2 + [2]*5 + [1]*1  # 0-5,6-7,8-15,16-17,18-22,23
            hour = random.choices(range(24), weights=hour_weights)[0]
            minute = random.randint(0, 59)
            travel_time = base_time + timedelta(days=day, hours=hour, minutes=minute)
            travel_times.append(travel_time)
    
    # 创建DataFrame
    df = pd.DataFrame({
        '订单 ID': order_ids,
        '起点区域': start_regions,
        '终点区域': end_regions,
        '出行时长（分钟）': durations,
        '车费': fares,
        '出行时间': travel_times
    })
    
    return df

# ==================== 2. 数据处理 ====================
def process_data(df):
    """
    数据清洗和预处理
    :param df: 原始数据
    :return: 清洗后的数据、按小时聚合的数据
    """
    print("="*50)
    print("数据处理阶段")
    print("="*50)
    
    # 2.1 过滤异常记录：出行时长≤2或≥120分钟
    initial_count = len(df)
    df_clean = df[(df['出行时长（分钟）'] > 2) & (df['出行时长（分钟）'] < 120)].copy()
    filtered_count = initial_count - len(df_clean)
    print(f"原始数据量: {initial_count}")
    print(f"过滤异常记录: {filtered_count}条")
    print(f"清洗后数据量: {len(df_clean)}")
    
    # 2.2 提取小时字段
    df_clean['出行小时'] = df_clean['出行时间'].dt.hour
    df_clean['出行日期'] = df_clean['出行时间'].dt.date
    
    # 2.3 按小时聚合统计
    hourly_stats = df_clean.groupby('出行小时').agg(
        订单总量=('订单 ID', 'count'),
        平均车费=('车费', 'mean'),
        平均时长=('出行时长（分钟）', 'mean')
    ).round(2).reset_index()
    
    print("\n各小时统计结果:")
    print(hourly_stats.to_string(index=False))
    
    return df_clean, hourly_stats

# ==================== 3. 统计分析 ====================
def statistical_analysis(df_clean):
    """
    统计分析：高峰占比、热门区域对
    :param df_clean: 清洗后的数据
    """
    print("\n" + "="*50)
    print("统计分析阶段")
    print("="*50)
    
    # 3.1 计算早晚高峰订单占比
    total_orders = len(df_clean)
    morning_peak = df_clean[(df_clean['出行小时'] >= 7) & (df_clean['出行小时'] <= 9)]
    evening_peak = df_clean[(df_clean['出行小时'] >= 17) & (df_clean['出行小时'] <= 19)]
    
    morning_ratio = len(morning_peak) / total_orders * 100
    evening_ratio = len(evening_peak) / total_orders * 100
    
    print(f"总订单量: {total_orders}")
    print(f"早高峰(7-9点)订单量: {len(morning_peak)}, 占比: {morning_ratio:.2f}%")
    print(f"晚高峰(17-19点)订单量: {len(evening_peak)}, 占比: {evening_ratio:.2f}%")
    print(f"早晚高峰合计占比: {(morning_ratio + evening_ratio):.2f}%")
    
    # 3.2 找出订单量最高的3个起点→终点热门出行区域对
    route_stats = df_clean.groupby(['起点区域', '终点区域']).agg(
        订单量=('订单 ID', 'count'),
        平均车费=('车费', 'mean'),
        平均时长=('出行时长（分钟）', 'mean')
    ).round(2).reset_index()
    
    top_routes = route_stats.sort_values('订单量', ascending=False).head(3)
    
    print("\n订单量最高的3个起点→终点区域对:")
    for idx, row in top_routes.iterrows():
        print(f"{idx+1}. {row['起点区域']} → {row['终点区域']}: "
              f"订单量{row['订单量']}, 平均车费{row['平均车费']}元, 平均时长{row['平均时长']}分钟")
    
    return morning_ratio, evening_ratio, top_routes

# ==================== 4. 可视化 ====================
def create_visualizations(df_clean, hourly_stats):
    """
    创建可视化图表
    :param df_clean: 清洗后的数据
    :param hourly_stats: 按小时聚合的数据
    """
    print("\n" + "="*50)
    print("可视化阶段")
    print("="*50)
    
    # 4.1 各小时订单量柱状图
    print("正在生成各小时订单量柱状图...")
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    
    bars = ax1.bar(hourly_stats['出行小时'], hourly_stats['订单总量'], 
                   color='#1f77b4', alpha=0.7, edgecolor='black')
    
    # 添加数据标签
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                 f'{int(height)}',
                 ha='center', va='bottom', fontsize=8)
    
    ax1.set_title('各小时订单量分布柱状图', fontsize=14, pad=20)
    ax1.set_xlabel('小时', fontsize=12)
    ax1.set_ylabel('订单量', fontsize=12)
    ax1.set_xticks(range(24))
    ax1.set_xticklabels([f'{h}时' for h in range(24)], rotation=45)
    ax1.grid(axis='y', linestyle='--', alpha=0.3)
    
    # 标注高峰时段
    ax1.axvspan(6.5, 9.5, color='yellow', alpha=0.2, label='早高峰')
    ax1.axvspan(16.5, 19.5, color='orange', alpha=0.2, label='晚高峰')
    ax1.legend()
    
    plt.tight_layout()
    plt.savefig('hourly_orders.png', dpi=300, bbox_inches='tight')
    print("柱状图已保存为: hourly_orders.png")
    
    # 4.2 区域间出行热度热力图
    print("正在生成区域间出行热度热力图...")
    regions = sorted(df_clean['起点区域'].unique())
    n = len(regions)
    
    # 创建区域间出行次数矩阵
    route_matrix = pd.crosstab(df_clean['起点区域'], df_clean['终点区域'])
    # 确保矩阵是n×n
    route_matrix = route_matrix.reindex(index=regions, columns=regions, fill_value=0)
    
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    im = ax2.imshow(route_matrix.values, cmap='YlOrRd', aspect='auto')
    
    # 设置轴标签
    ax2.set_xticks(range(n))
    ax2.set_yticks(range(n))
    ax2.set_xticklabels(regions, rotation=45, ha='right')
    ax2.set_yticklabels(regions)
    
    # 添加数据标签
    for i in range(n):
        for j in range(n):
            text = ax2.text(j, i, route_matrix.iloc[i, j],
                           ha="center", va="center", 
                           color="white" if route_matrix.iloc[i, j] > route_matrix.max().max()/2 else "black",
                           fontsize=8)
    
    ax2.set_title('区域间出行热度热力图', fontsize=14, pad=20)
    ax2.set_xlabel('终点区域', fontsize=12)
    ax2.set_ylabel('起点区域', fontsize=12)
    
    # 添加颜色条
    cbar = ax2.figure.colorbar(im, ax=ax2)
    cbar.set_label('出行次数', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('route_heatmap.png', dpi=300, bbox_inches='tight')
    print("热力图已保存为: route_heatmap.png")
    
    # 显示图表
    plt.show()
    
    # 4.3 图表优势说明
    print("\n" + "="*50)
    print("图表展示优势说明")
    print("="*50)
    print("\n1. 各小时订单量柱状图优势：")
    print("   - 【趋势直观】通过柱形高度直观展示24小时订单量的变化趋势和分布规律")
    print("   - 【时段识别】易于快速识别早高峰、晚高峰等关键业务时段")
    print("   - 【量化对比】支持快速对比不同时段的订单量差异，发现业务波动规律")
    print("   - 【数据精确】柱顶数据标签让具体数值一目了然，便于精确读取")
    print("   - 【标注灵活】可通过颜色区块标注重点关注时段（如早晚高峰），突出关键信息")
    print("   - 【辅助决策】为司机运力调度、营销活动时段选择提供直观的数据依据")
    
    print("\n2. 区域间出行热度热力图优势：")
    print("   - 【直观性】以颜色深浅（颜色编码）直观表示区域间出行热度，符合人类视觉认知习惯")
    print("   - 【全局视野】一次性展示所有区域间的出行关联，形成完整的区域联系网络视图")
    print("   - 【热点识别】可快速发现热门出行线路（颜色最深的格子）和冷门区域")
    print("   - 【对称性分析】便于观察区域间的双向流量是否对称（如A→B和B→A的流量差异）")
    print("   - 【空间关联】清晰展示城市功能区之间的通勤特征（如住宅区到商业区的早高峰流向）")
    print("   - 【决策支持】为运力调度、价格策略制定提供直观的数据支撑")
    print("   - 行和列清晰对应起点和终点区域，单元格内的数值提供精确的出行次数信息")
    
    return fig1, fig2

# ==================== 主函数 ====================
def main():
    """主执行函数"""
    print("="*60)
    print("城市一周网约车出行数据分析系统")
    print("="*60)
    
    # 1. 生成模拟数据
    print("\n[1/4] 生成模拟数据...")
    df = generate_simulation_data(days=7, orders_per_day=1500)
    print("模拟数据生成完成！")
    
    # 2. 数据处理
    print("\n[2/4] 数据处理中...")
    df_clean, hourly_stats = process_data(df)
    
    # 3. 统计分析
    print("\n[3/4] 统计分析中...")
    statistical_analysis(df_clean)
    
    # 4. 可视化
    print("\n[4/4] 创建可视化图表...")
    create_visualizations(df_clean, hourly_stats)
    
    print("\n" + "="*60)
    print("数据分析完成！图表已保存到当前目录")
    print("="*60)

if __name__ == "__main__":
    main()
