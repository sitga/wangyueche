# -*- coding: utf-8 -*-
"""
网约车出行数据分析脚本
功能：数据处理、统计分析、可视化展示
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from datetime import datetime, timedelta
import random

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def generate_sample_data(num_records=1000):
    """
    生成模拟的网约车出行数据
    参数: num_records - 生成的记录数量
    返回: DataFrame格式的数据
    """
    np.random.seed(42)
    random.seed(42)
    
    areas = ['朝阳区', '海淀区', '东城区', '西城区', '丰台区', '石景山区', '通州区', '大兴区']
    
    data = []
    base_date = datetime(2024, 3, 18)
    
    for i in range(num_records):
        order_id = f'ORD{str(i+1).zfill(6)}'
        start_area = random.choice(areas)
        end_area = random.choice([a for a in areas if a != start_area])
        
        duration = np.random.choice(
            [np.random.randint(5, 60), np.random.randint(60, 90)],
            p=[0.85, 0.15]
        )
        
        base_fare = 13
        fare = base_fare + duration * 0.5 + np.random.uniform(-5, 10)
        fare = round(fare, 1)
        
        day_offset = random.randint(0, 6)
        hour = random.choices(
            range(24),
            weights=[1,1,1,1,2,3,8,10,9,6,5,5,6,5,5,6,8,10,9,7,5,4,3,2]
        )[0]
        minute = random.randint(0, 59)
        travel_time = base_date + timedelta(days=day_offset, hours=hour, minutes=minute)
        
        data.append({
            '订单ID': order_id,
            '起点区域': start_area,
            '终点区域': end_area,
            '出行时长(分钟)': duration,
            '车费': fare,
            '出行时间': travel_time
        })
    
    return pd.DataFrame(data)


def process_data(df):
    """
    数据处理：过滤异常记录、提取小时字段、按小时聚合统计
    参数: df - 原始数据DataFrame
    返回: 处理后的DataFrame和按小时聚合的统计数据
    """
    print("=" * 50)
    print("【数据处理阶段】")
    print("=" * 50)
    
    original_count = len(df)
    print(f"原始数据记录数: {original_count}")
    
    df_filtered = df[(df['出行时长(分钟)'] > 2) & (df['出行时长(分钟)'] < 120)].copy()
    filtered_count = len(df_filtered)
    print(f"过滤异常记录数: {original_count - filtered_count}")
    print(f"过滤后记录数: {filtered_count}")
    
    df_filtered['小时'] = df_filtered['出行时间'].dt.hour
    df_filtered['日期'] = df_filtered['出行时间'].dt.date
    
    hourly_stats = df_filtered.groupby('小时').agg(
        订单总量=('订单ID', 'count'),
        平均车费=('车费', 'mean')
    ).reset_index()
    
    hourly_stats['平均车费'] = hourly_stats['平均车费'].round(2)
    
    print("\n每小时订单统计:")
    print(hourly_stats.to_string(index=False))
    
    return df_filtered, hourly_stats


def statistical_analysis(df):
    """
    统计分析：计算高峰期订单占比、找出热门出行区域对
    参数: df - 处理后的DataFrame
    返回: 统计结果字典
    """
    print("\n" + "=" * 50)
    print("【统计分析阶段】")
    print("=" * 50)
    
    total_orders = len(df)
    
    morning_peak = df[(df['小时'] >= 7) & (df['小时'] < 9)]
    morning_count = len(morning_peak)
    morning_ratio = (morning_count / total_orders) * 100
    
    evening_peak = df[(df['小时'] >= 17) & (df['小时'] < 19)]
    evening_count = len(evening_peak)
    evening_ratio = (evening_count / total_orders) * 100
    
    print(f"\n早高峰(7-9点)订单数: {morning_count}, 占比: {morning_ratio:.2f}%")
    print(f"晚高峰(17-19点)订单数: {evening_count}, 占比: {evening_ratio:.2f}%")
    print(f"高峰期总占比: {morning_ratio + evening_ratio:.2f}%")
    
    route_stats = df.groupby(['起点区域', '终点区域']).size().reset_index(name='订单量')
    route_stats = route_stats.sort_values('订单量', ascending=False)
    
    top3_routes = route_stats.head(3)
    
    print("\n热门出行区域对TOP3:")
    for idx, row in top3_routes.iterrows():
        print(f"  {row['起点区域']} → {row['终点区域']}: {row['订单量']}单")
    
    return {
        'total_orders': total_orders,
        'morning_peak_count': morning_count,
        'morning_peak_ratio': morning_ratio,
        'evening_peak_count': evening_count,
        'evening_peak_ratio': evening_ratio,
        'top3_routes': top3_routes,
        'route_stats': route_stats
    }


def visualize_data(hourly_stats, route_stats, areas):
    """
    可视化：绘制小时订单量柱状图和区域间出行热度热力图
    参数: hourly_stats - 每小时统计数据
         route_stats - 区域间出行统计
         areas - 区域列表
    """
    print("\n" + "=" * 50)
    print("【可视化阶段】")
    print("=" * 50)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    ax1 = axes[0]
    colors = ['#3498db' if h not in [7, 8, 17, 18] else '#e74c3c' for h in hourly_stats['小时']]
    bars = ax1.bar(hourly_stats['小时'], hourly_stats['订单总量'], color=colors, edgecolor='white', linewidth=0.5)
    
    ax1.set_xlabel('小时', fontsize=12)
    ax1.set_ylabel('订单量', fontsize=12)
    ax1.set_title('各小时订单量分布柱状图', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(24))
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, val in zip(bars, hourly_stats['订单总量']):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                str(val), ha='center', va='bottom', fontsize=8)
    
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#3498db', label='普通时段'),
                      Patch(facecolor='#e74c3c', label='高峰时段')]
    ax1.legend(handles=legend_elements, loc='upper right')
    
    ax2 = axes[1]
    heatmap_data = np.zeros((len(areas), len(areas)))
    area_to_idx = {area: idx for idx, area in enumerate(areas)}
    
    for _, row in route_stats.iterrows():
        if row['起点区域'] in area_to_idx and row['终点区域'] in area_to_idx:
            i = area_to_idx[row['起点区域']]
            j = area_to_idx[row['终点区域']]
            heatmap_data[i, j] = row['订单量']
    
    im = ax2.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
    
    ax2.set_xticks(range(len(areas)))
    ax2.set_yticks(range(len(areas)))
    ax2.set_xticklabels(areas, rotation=45, ha='right', fontsize=9)
    ax2.set_yticklabels(areas, fontsize=9)
    ax2.set_xlabel('终点区域', fontsize=12)
    ax2.set_ylabel('起点区域', fontsize=12)
    ax2.set_title('区域间出行热度热力图', fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax2)
    cbar.set_label('订单量', fontsize=10)
    
    for i in range(len(areas)):
        for j in range(len(areas)):
            if heatmap_data[i, j] > 0:
                text_color = 'white' if heatmap_data[i, j] > heatmap_data.max() * 0.6 else 'black'
                ax2.text(j, i, int(heatmap_data[i, j]), ha='center', va='center', 
                        color=text_color, fontsize=8)
    
    plt.tight_layout()
    plt.savefig('网约车数据分析可视化.png', dpi=150, bbox_inches='tight')
    print("图表已保存为: 网约车数据分析可视化.png")
    plt.show()
    
    print("\n【图表展示优势说明】")
    print("-" * 50)
    print("1. 柱状图优势:")
    print("   • 直观展示各时段订单量的绝对数值，便于快速比较")
    print("   • 清晰呈现时间维度的分布规律，识别高峰和低谷")
    print("   • 通过颜色区分高峰时段，突出关键业务时段")
    print("   • 适合展示单一指标(订单量)的时间序列变化")
    print("\n2. 热力图优势:")
    print("   • 同时展示两个维度(起点-终点)的关系矩阵，信息密度高")
    print("   • 通过颜色深浅快速识别热门和冷门出行路线")
    print("   • 发现区域间的出行规律和潜在需求热点")
    print("   • 适合展示多区域间的流量分布和关联强度")
    print("   • 直观呈现OD(Origin-Destination)流向特征")
    print("   • 支持运营决策：车辆调度、定价策略优化")


def main():
    """
    主函数：协调整个分析流程
    """
    print("\n" + "=" * 60)
    print("       网约车出行数据分析系统")
    print("=" * 60)
    
    print("\n正在生成模拟数据...")
    df = generate_sample_data(1000)
    print(f"成功生成 {len(df)} 条出行记录")
    
    df_processed, hourly_stats = process_data(df)
    
    stats_result = statistical_analysis(df_processed)
    
    areas = ['朝阳区', '海淀区', '东城区', '西城区', '丰台区', '石景山区', '通州区', '大兴区']
    visualize_data(hourly_stats, stats_result['route_stats'], areas)
    
    print("\n" + "=" * 60)
    print("       分析完成！")
    print("=" * 60)
    
    return df_processed, hourly_stats, stats_result


if __name__ == '__main__':
    df_processed, hourly_stats, stats_result = main()
