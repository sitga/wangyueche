"""
城市网约车出行数据分析
使用 Python + Pandas + Matplotlib 技术栈
功能：数据处理、统计分析、可视化
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体，确保图表能正确显示中文
def set_chinese_font():
    """配置 Matplotlib 中文字体"""
    # 尝试常见的中文字体
    chinese_fonts = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS', 'WenQuanYi Micro Hei']
    font_found = False
    
    for font_name in chinese_fonts:
        try:
            plt.rcParams['font.sans-serif'] = [font_name]
            plt.rcParams['axes.unicode_minus'] = False
            font_found = True
            print(f"成功设置中文字体: {font_name}")
            break
        except:
            continue
    
    if not font_found:
        print("警告：未找到合适的中文字体，图表中文可能显示为方块")
    
    return font_found

# 1. 数据处理模块
def load_and_clean_data(file_path):
    """
    加载数据并清洗异常记录
    
    参数:
        file_path: CSV 数据文件路径
    
    返回:
        cleaned_df: 清洗后的 DataFrame
        original_count: 原始记录数
        removed_count: 移除的异常记录数
    """
    # 读取 CSV 数据
    df = pd.read_csv(file_path)
    original_count = len(df)
    
    print(f"原始数据记录数: {original_count}")
    
    # 将出行时间转换为 datetime 类型
    df['出行时间'] = pd.to_datetime(df['出行时间'])
    
    # 提取小时字段（0-23）
    df['小时'] = df['出行时间'].dt.hour
    
    # 过滤异常记录：出行时长 <= 2 分钟 或 >= 120 分钟
    # 保留正常范围 (2, 120) 内的记录
    cleaned_df = df[(df['出行时长'] > 2) & (df['出行时长'] < 120)].copy()
    removed_count = original_count - len(cleaned_df)
    
    print(f"清洗后数据记录数: {len(cleaned_df)}")
    print(f"移除异常记录数: {removed_count} ({removed_count/original_count*100:.2f}%)")
    
    return cleaned_df, original_count, removed_count


def aggregate_by_hour(df):
    """
    按小时聚合统计订单总量和平均车费
    
    参数:
        df: 清洗后的 DataFrame
    
    返回:
        hourly_stats: 每小时统计结果的 DataFrame
    """
    # 按小时分组聚合
    hourly_stats = df.groupby('小时').agg({
        '订单ID': 'count',      # 统计订单数量
        '车费': 'mean'          # 计算平均车费
    }).reset_index()
    
    # 重命名列
    hourly_stats.columns = ['小时', '订单总量', '平均车费']
    
    # 确保所有 24 个小时都有数据（没有订单的小时填充为 0）
    all_hours = pd.DataFrame({'小时': range(24)})
    hourly_stats = all_hours.merge(hourly_stats, on='小时', how='left').fillna(0)
    hourly_stats['订单总量'] = hourly_stats['订单总量'].astype(int)
    
    return hourly_stats


# 2. 统计分析模块
def analyze_peak_hours(df):
    """
    分析早晚高峰订单占比
    
    参数:
        df: 清洗后的 DataFrame
    
    返回:
        morning_peak_ratio: 早高峰占比
        evening_peak_ratio: 晚高峰占比
        morning_orders: 早高峰订单数
        evening_orders: 晚高峰订单数
        total_orders: 总订单数
    """
    total_orders = len(df)
    
    # 早高峰：7-9 点（包含 7 点，不包含 10 点）
    morning_orders = len(df[(df['小时'] >= 7) & (df['小时'] <= 9)])
    morning_peak_ratio = morning_orders / total_orders * 100
    
    # 晚高峰：17-19 点（包含 17 点，不包含 20 点）
    evening_orders = len(df[(df['小时'] >= 17) & (df['小时'] <= 19)])
    evening_peak_ratio = evening_orders / total_orders * 100
    
    return morning_peak_ratio, evening_peak_ratio, morning_orders, evening_orders, total_orders


def find_top_routes(df, top_n=3):
    """
    找出订单量最高的热门出行区域对
    
    参数:
        df: 清洗后的 DataFrame
        top_n: 返回前几名，默认为 3
    
    返回:
        top_routes: 热门区域对 DataFrame
    """
    # 组合起点和终点区域
    df['区域对'] = df['起点区域'] + ' → ' + df['终点区域']
    
    # 统计每个区域对的订单量
    route_stats = df.groupby('区域对').agg({
        '订单ID': 'count',
        '车费': 'mean',
        '出行时长': 'mean'
    }).reset_index()
    
    route_stats.columns = ['区域对', '订单量', '平均车费', '平均时长']
    route_stats = route_stats.sort_values('订单量', ascending=False)
    
    # 获取前 N 个热门区域对
    top_routes = route_stats.head(top_n)
    
    return top_routes


# 3. 可视化模块
def plot_hourly_orders(hourly_stats):
    """
    绘制各小时订单量柱状图
    
    展示优势：
    - 柱状图能清晰展示每个小时的订单数量对比
    - 便于识别高峰时段和低谷时段
    - 可以直观看出一天中订单量的分布趋势
    
    参数:
        hourly_stats: 每小时统计 DataFrame
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # 绘制柱状图
    bars = ax.bar(hourly_stats['小时'], hourly_stats['订单总量'], 
                   color='steelblue', edgecolor='navy', alpha=0.8)
    
    # 高亮早晚高峰时段
    for i, bar in enumerate(bars):
        hour = hourly_stats.iloc[i]['小时']
        if 7 <= hour <= 9:  # 早高峰
            bar.set_color('orange')
            bar.set_alpha(0.9)
        elif 17 <= hour <= 19:  # 晚高峰
            bar.set_color('red')
            bar.set_alpha(0.9)
    
    # 设置图表标题和标签
    ax.set_title('各小时网约车订单量分布', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('小时 (0-23)', fontsize=12)
    ax.set_ylabel('订单数量', fontsize=12)
    ax.set_xticks(range(24))
    ax.set_xticklabels([f'{h}:00' for h in range(24)], rotation=45)
    
    # 添加网格线
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.set_axisbelow(True)
    
    # 添加数值标签
    for i, bar in enumerate(bars):
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=8)
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='orange', label='早高峰 (7-9点)'),
        Patch(facecolor='red', label='晚高峰 (17-19点)'),
        Patch(facecolor='steelblue', label='其他时段')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    plt.savefig('hourly_orders.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n柱状图说明：")
    print("- 橙色柱表示早高峰时段（7-9点）")
    print("- 红色柱表示晚高峰时段（17-19点）")
    print("- 蓝色柱表示其他时段")
    print("- 柱状图优势：清晰展示各时段订单量对比，便于识别高峰低谷")


def plot_route_heatmap(df):
    """
    绘制区域间出行热度热力图
    
    展示优势：
    - 热力图能直观展示区域间的出行热度关系
    - 颜色深浅一目了然，便于快速识别热门路线
    - 矩阵形式展示起点-终点组合，全面呈现区域间流动情况
    
    参数:
        df: 清洗后的 DataFrame
    """
    # 创建区域间订单量透视表
    route_matrix = df.pivot_table(
        values='订单ID', 
        index='起点区域', 
        columns='终点区域', 
        aggfunc='count',
        fill_value=0
    )
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 绘制热力图
    im = ax.imshow(route_matrix.values, cmap='YlOrRd', aspect='auto')
    
    # 设置坐标轴
    ax.set_xticks(np.arange(len(route_matrix.columns)))
    ax.set_yticks(np.arange(len(route_matrix.index)))
    ax.set_xticklabels(route_matrix.columns)
    ax.set_yticklabels(route_matrix.index)
    
    # 旋转 x 轴标签
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # 添加颜色条
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.set_ylabel('订单数量', rotation=-90, va="bottom", fontsize=12)
    
    # 在每个单元格中显示数值
    for i in range(len(route_matrix.index)):
        for j in range(len(route_matrix.columns)):
            value = route_matrix.iloc[i, j]
            text_color = 'white' if value > route_matrix.values.max() / 2 else 'black'
            ax.text(j, i, int(value), ha="center", va="center", 
                   color=text_color, fontsize=11, fontweight='bold')
    
    # 设置标题
    ax.set_title('区域间出行热度热力图', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('终点区域', fontsize=12)
    ax.set_ylabel('起点区域', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('route_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n热力图说明：")
    print("- 颜色越深表示该区域对的订单量越高")
    print("- 矩阵形式展示所有起点→终点组合")
    print("- 热力图优势：直观展示区域间流动热度，快速识别热门路线")


# 主程序
def main():
    """主函数：执行完整的数据分析流程"""
    
    print("=" * 60)
    print("城市网约车出行数据分析系统")
    print("=" * 60)
    
    # 设置中文字体
    set_chinese_font()
    
    # 1. 数据加载与清洗
    print("\n【步骤 1】数据加载与清洗")
    print("-" * 40)
    df, original_count, removed_count = load_and_clean_data('ride_hailing_data.csv')
    
    # 2. 按小时聚合统计
    print("\n【步骤 2】按小时聚合统计")
    print("-" * 40)
    hourly_stats = aggregate_by_hour(df)
    print("\n每小时订单统计：")
    print(hourly_stats.to_string(index=False))
    
    # 3. 统计分析
    print("\n【步骤 3】统计分析")
    print("-" * 40)
    
    # 早晚高峰分析
    morning_ratio, evening_ratio, morning_orders, evening_orders, total = analyze_peak_hours(df)
    print(f"\n早晚高峰订单分析：")
    print(f"  总订单数: {total}")
    print(f"  早高峰 (7-9点): {morning_orders} 单, 占比 {morning_ratio:.2f}%")
    print(f"  晚高峰 (17-19点): {evening_orders} 单, 占比 {evening_ratio:.2f}%")
    print(f"  高峰时段合计占比: {morning_ratio + evening_ratio:.2f}%")
    
    # 热门区域对分析
    print(f"\n热门出行区域对 (Top 3)：")
    top_routes = find_top_routes(df, top_n=3)
    for idx, row in top_routes.iterrows():
        print(f"  {row['区域对']}: {int(row['订单量'])} 单, "
              f"平均车费 ¥{row['平均车费']:.2f}, 平均时长 {row['平均时长']:.1f} 分钟")
    
    # 4. 可视化
    print("\n【步骤 4】数据可视化")
    print("-" * 40)
    
    # 绘制各小时订单量柱状图
    plot_hourly_orders(hourly_stats)
    
    # 绘制区域间出行热度热力图
    plot_route_heatmap(df)
    
    print("\n" + "=" * 60)
    print("分析完成！图表已保存为：")
    print("  - hourly_orders.png (各小时订单量柱状图)")
    print("  - route_heatmap.png (区域间出行热度热力图)")
    print("=" * 60)


if __name__ == '__main__':
    main()
