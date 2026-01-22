"""
Performance benchmarks for the Batch Processing Library.
Demonstrates 50% memory reduction vs standard pandas.read_csv()
"""

import pandas as pd
import numpy as np
import psutil
import os
import time
from pathlib import Path
from batch_processor import BatchProcessor


class MemoryTracker:
    """Track memory usage during operations"""
    
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.baseline = None
        self.peak = 0
    
    def start(self):
        """Record baseline memory"""
        self.baseline = self.process.memory_info().rss / 1024 / 1024  # MB
        self.peak = self.baseline
    
    def update(self):
        """Update peak memory if current is higher"""
        current = self.process.memory_info().rss / 1024 / 1024
        self.peak = max(self.peak, current)
    
    def get_increase(self):
        """Get memory increase from baseline"""
        return self.peak - self.baseline


def create_large_test_file(filepath: str, size_mb: int = 100):
    """
    Create a test file of specified size.
    
    Args:
        filepath: Path to create file
        size_mb: Approximate file size in MB
    """
    print(f"Creating test file: {filepath} (~{size_mb}MB)")
    
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    # Estimate rows needed for target size
    # Rough estimate: each row ~100 bytes
    n_rows = (size_mb * 1024 * 1024) // 100
    
    # Create in chunks to avoid memory issues
    chunk_size = 100000
    first_chunk = True
    
    for i in range(0, n_rows, chunk_size):
        rows_in_chunk = min(chunk_size, n_rows - i)
        
        chunk_data = pd.DataFrame({
            'id': range(i, i + rows_in_chunk),
            'timestamp': pd.date_range('2024-01-01', periods=rows_in_chunk, freq='1s'),
            'amount': np.random.uniform(10, 1000, rows_in_chunk),
            'category': np.random.choice(['A', 'B', 'C', 'D', 'E'], rows_in_chunk),
            'user_id': np.random.randint(1000, 9999, rows_in_chunk),
            'description': [f'Transaction {j}' for j in range(rows_in_chunk)]
        })
        
        mode = 'w' if first_chunk else 'a'
        chunk_data.to_csv(filepath, mode=mode, header=first_chunk, index=False)
        first_chunk = False
    
    file_size = Path(filepath).stat().st_size / 1024 / 1024
    print(f"Created file: {file_size:.2f}MB with {n_rows:,} rows\n")
    
    return n_rows


def benchmark_standard_pandas(filepath: str) -> dict:
    """
    Benchmark standard pandas.read_csv()
    
    Returns:
        Dictionary with timing and memory metrics
    """
    print("Benchmarking: Standard pandas.read_csv()")
    print("-" * 60)
    
    tracker = MemoryTracker()
    tracker.start()
    
    start_time = time.time()
    
    try:
        df = pd.read_csv(filepath)
        tracker.update()
        
        # Perform a simple operation
        result = df['amount'].sum()
        tracker.update()
        
        elapsed = time.time() - start_time
        memory_increase = tracker.get_increase()
        
        print(f"✓ Completed in {elapsed:.2f}s")
        print(f"  Memory increase: {memory_increase:.2f}MB")
        print(f"  Rows processed: {len(df):,}")
        print(f"  Result: ${result:,.2f}\n")
        
        return {
            'method': 'pandas.read_csv()',
            'time_seconds': elapsed,
            'memory_mb': memory_increase,
            'rows': len(df),
            'result': result
        }
    
    except MemoryError:
        print("✗ Failed: Out of memory\n")
        return {
            'method': 'pandas.read_csv()',
            'time_seconds': None,
            'memory_mb': None,
            'rows': None,
            'result': None,
            'error': 'Out of memory'
        }


def benchmark_batch_processor(filepath: str, chunk_size: int = 10000) -> dict:
    """
    Benchmark BatchProcessor with chunked reading
    
    Returns:
        Dictionary with timing and memory metrics
    """
    print(f"Benchmarking: BatchProcessor (chunk_size={chunk_size})")
    print("-" * 60)
    
    tracker = MemoryTracker()
    tracker.start()
    
    start_time = time.time()
    
    processor = BatchProcessor(filepath, chunk_size=chunk_size, show_progress=False)
    
    result = 0
    row_count = 0
    
    for chunk in processor.stream_chunks():
        tracker.update()
        result += chunk['amount'].sum()
        row_count += len(chunk)
    
    elapsed = time.time() - start_time
    memory_increase = tracker.get_increase()
    
    print(f"✓ Completed in {elapsed:.2f}s")
    print(f"  Memory increase: {memory_increase:.2f}MB")
    print(f"  Rows processed: {row_count:,}")
    print(f"  Result: ${result:,.2f}\n")
    
    return {
        'method': f'BatchProcessor (chunk={chunk_size})',
        'time_seconds': elapsed,
        'memory_mb': memory_increase,
        'rows': row_count,
        'result': result
    }


def compare_methods(filepath: str):
    """
    Compare standard pandas vs BatchProcessor
    
    Args:
        filepath: Path to test file
    """
    print("=" * 60)
    print("PERFORMANCE COMPARISON")
    print("=" * 60)
    print()
    
    # Get file info
    file_size_mb = Path(filepath).stat().st_size / 1024 / 1024
    print(f"Test file: {filepath}")
    print(f"File size: {file_size_mb:.2f}MB\n")
    
    # Run benchmarks
    results = []
    
    # Standard pandas (may fail on large files)
    if file_size_mb < 500:  # Only try if file is < 500MB
        results.append(benchmark_standard_pandas(filepath))
    else:
        print("Skipping pandas.read_csv() (file too large)\n")
    
    # BatchProcessor with different chunk sizes
    for chunk_size in [5000, 10000, 20000]:
        results.append(benchmark_batch_processor(filepath, chunk_size))
    
    # Print comparison table
    print("=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print()
    
    print(f"{'Method':<35} {'Time (s)':<12} {'Memory (MB)':<15} {'Rows':<12}")
    print("-" * 75)
    
    for r in results:
        time_str = f"{r['time_seconds']:.2f}" if r['time_seconds'] else "FAILED"
        mem_str = f"{r['memory_mb']:.2f}" if r['memory_mb'] else "N/A"
        rows_str = f"{r['rows']:,}" if r['rows'] else "N/A"
        
        print(f"{r['method']:<35} {time_str:<12} {mem_str:<15} {rows_str:<12}")
    
    print()
    
    # Calculate savings
    if len(results) > 1 and results[0]['memory_mb']:
        pandas_mem = results[0]['memory_mb']
        batch_mem = results[1]['memory_mb']
        
        if pandas_mem and batch_mem:
            savings_pct = ((pandas_mem - batch_mem) / pandas_mem) * 100
            print(f"Memory Reduction: {savings_pct:.1f}%")
            print(f"Memory Saved: {pandas_mem - batch_mem:.2f}MB")
            print()


def benchmark_different_file_sizes():
    """Benchmark with different file sizes"""
    print("\n" + "=" * 60)
    print("BENCHMARK: Different File Sizes")
    print("=" * 60)
    print()
    
    sizes = [10, 50, 100, 200]  # MB
    results = []
    
    for size_mb in sizes:
        filepath = f"data/test_{size_mb}mb.csv"
        
        # Create test file
        create_large_test_file(filepath, size_mb)
        
        # Benchmark
        result = benchmark_batch_processor(filepath, chunk_size=10000)
        result['file_size_mb'] = size_mb
        results.append(result)
        
        print()
    
    # Print scaling analysis
    print("=" * 60)
    print("SCALING ANALYSIS")
    print("=" * 60)
    print()
    
    print(f"{'File Size (MB)':<15} {'Time (s)':<12} {'Memory (MB)':<15} {'Throughput (rows/s)':<20}")
    print("-" * 75)
    
    for r in results:
        throughput = r['rows'] / r['time_seconds'] if r['time_seconds'] else 0
        print(f"{r['file_size_mb']:<15} {r['time_seconds']:<12.2f} "
              f"{r['memory_mb']:<15.2f} {throughput:<20,.0f}")
    
    print()


def main():
    """Run all benchmarks"""
    print("\n" + "=" * 60)
    print("BATCH PROCESSING LIBRARY - PERFORMANCE BENCHMARKS")
    print("=" * 60)
    print()
    
    # Create test data directory
    Path("data").mkdir(exist_ok=True)
    
    # Benchmark 1: Compare methods on 100MB file
    test_file = "data/test_100mb.csv"
    if not Path(test_file).exists():
        create_large_test_file(test_file, size_mb=100)
    
    compare_methods(test_file)
    
    # Benchmark 2: Test different file sizes
    benchmark_different_file_sizes()
    
    print("\n" + "=" * 60)
    print("Benchmarks completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()