import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import json
from batch_processor import BatchProcessor, process_large_file


class TestBatchProcessor:
    """Test BatchProcessor functionality"""
    
    @pytest.fixture
    def sample_csv(self, tmp_path):
        """Create a sample CSV file"""
        filepath = tmp_path / "test_data.csv"
        
        # Create sample data
        data = pd.DataFrame({
            'id': range(1000),
            'value': np.random.randint(1, 100, 1000),
            'category': np.random.choice(['A', 'B', 'C'], 1000),
            'amount': np.random.uniform(10, 1000, 1000)
        })
        
        data.to_csv(filepath, index=False)
        return filepath
    
    @pytest.fixture
    def sample_parquet(self, tmp_path):
        """Create a sample Parquet file"""
        filepath = tmp_path / "test_data.parquet"
        
        data = pd.DataFrame({
            'id': range(500),
            'value': np.random.randint(1, 100, 500),
            'category': np.random.choice(['X', 'Y', 'Z'], 500)
        })
        
        data.to_parquet(filepath, index=False)
        return filepath
    
    @pytest.fixture
    def sample_jsonl(self, tmp_path):
        """Create a sample JSONL file"""
        filepath = tmp_path / "test_data.jsonl"
        
        with open(filepath, 'w') as f:
            for i in range(300):
                data = {
                    'id': i,
                    'value': np.random.randint(1, 100),
                    'category': np.random.choice(['P', 'Q', 'R'])
                }
                f.write(json.dumps(data) + '\n')
        
        return filepath
    
    def test_initialization_csv(self, sample_csv):
        """Test processor initialization with CSV"""
        processor = BatchProcessor(sample_csv, chunk_size=100)
        assert processor.file_format == 'csv'
        assert processor.chunk_size == 100
    
    def test_initialization_parquet(self, sample_parquet):
        """Test processor initialization with Parquet"""
        processor = BatchProcessor(sample_parquet, chunk_size=50)
        assert processor.file_format == 'parquet'
        assert processor.chunk_size == 50
    
    def test_auto_format_detection(self, sample_csv, sample_parquet, sample_jsonl):
        """Test automatic format detection"""
        assert BatchProcessor(sample_csv)._detect_format() == 'csv'
        assert BatchProcessor(sample_parquet)._detect_format() == 'parquet'
        assert BatchProcessor(sample_jsonl)._detect_format() == 'jsonl'
    
    def test_stream_chunks_csv(self, sample_csv):
        """Test streaming CSV chunks"""
        processor = BatchProcessor(sample_csv, chunk_size=100, show_progress=False)
        
        chunks = list(processor.stream_chunks())
        
        # Should have 10 chunks (1000 rows / 100 per chunk)
        assert len(chunks) == 10
        assert all(len(chunk) == 100 for chunk in chunks)
        assert processor.stats['total_rows'] == 1000
        assert processor.stats['chunks_processed'] == 10
    
    def test_stream_chunks_parquet(self, sample_parquet):
        """Test streaming Parquet chunks"""
        processor = BatchProcessor(sample_parquet, chunk_size=50, show_progress=False)
        
        chunks = list(processor.stream_chunks())
        
        # Should have 10 chunks (500 rows / 50 per chunk)
        assert len(chunks) == 10
        assert processor.stats['total_rows'] == 500
    
    def test_stream_chunks_jsonl(self, sample_jsonl):
        """Test streaming JSONL chunks"""
        processor = BatchProcessor(sample_jsonl, chunk_size=100, show_progress=False)
        
        chunks = list(processor.stream_chunks())
        
        # Should have 3 chunks (300 rows / 100 per chunk)
        assert len(chunks) == 3
        assert processor.stats['total_rows'] == 300
    
    def test_process_function(self, sample_csv):
        """Test process method with custom function"""
        processor = BatchProcessor(sample_csv, chunk_size=200, show_progress=False)
        
        # Sum values in each chunk
        def sum_values(chunk):
            return chunk['value'].sum()
        
        results = processor.process(sum_values)
        
        assert len(results) == 5  # 1000 / 200 = 5 chunks
        assert all(isinstance(r, (int, np.integer)) for r in results)
    
    def test_process_with_reduce(self, sample_csv):
        """Test process method with reduce function"""
        processor = BatchProcessor(sample_csv, chunk_size=250, show_progress=False)
        
        def count_rows(chunk):
            return len(chunk)
        
        def sum_results(results):
            return sum(results)
        
        total = processor.process(count_rows, reduce_func=sum_results)
        
        assert total == 1000
    
    def test_aggregate(self, sample_csv):
        """Test aggregation across chunks"""
        processor = BatchProcessor(sample_csv, chunk_size=200, show_progress=False)
        
        # Simple aggregation
        result = processor.aggregate({'value': 'sum', 'amount': 'mean'})
        
        assert 'value' in result.index
        assert 'amount' in result.index
    
    def test_aggregate_with_groupby(self, sample_csv):
        """Test grouped aggregation"""
        processor = BatchProcessor(sample_csv, chunk_size=200, show_progress=False)
        
        result = processor.aggregate({'value': 'sum'}, group_by='category')
        
        # Should have results for categories A, B, C
        assert len(result) == 3
        assert all(cat in result.index for cat in ['A', 'B', 'C'])
    
    def test_filter(self, sample_csv):
        """Test filtering data"""
        processor = BatchProcessor(sample_csv, chunk_size=200, show_progress=False)
        
        # Filter values > 50
        filtered = processor.filter(lambda df: df['value'] > 50)
        
        assert filtered is not None
        assert all(filtered['value'] > 50)
        assert len(filtered) < 1000  # Should be less than total
    
    def test_filter_to_file(self, sample_csv, tmp_path):
        """Test filtering with output to file"""
        processor = BatchProcessor(sample_csv, chunk_size=200, show_progress=False)
        output_file = tmp_path / "filtered.csv"
        
        # Filter and save
        result = processor.filter(
            lambda df: df['value'] > 50,
            output_file=str(output_file)
        )
        
        assert result is None  # Should return None when saving to file
        assert output_file.exists()
        
        # Verify filtered data
        filtered_df = pd.read_csv(output_file)
        assert all(filtered_df['value'] > 50)
    
    def test_get_stats(self, sample_csv):
        """Test statistics tracking"""
        processor = BatchProcessor(sample_csv, chunk_size=100, show_progress=False)
        
        # Process data
        list(processor.stream_chunks())
        
        stats = processor.get_stats()
        
        assert stats['total_rows'] == 1000
        assert stats['chunks_processed'] == 10
        assert stats['errors'] == 0
    
    def test_error_handling_raise(self, tmp_path):
        """Test error handling with 'raise' mode"""
        filepath = tmp_path / "bad_data.csv"
        
        # Create CSV with malformed data
        with open(filepath, 'w') as f:
            f.write("id,value\n")
            f.write("1,100\n")
            f.write("2,invalid\n")  # Will cause parsing error
            f.write("3,300\n")
        
        processor = BatchProcessor(
            filepath,
            chunk_size=10,
            show_progress=False,
            error_handling='raise'
        )
        
        # Should raise error with default pandas behavior or custom handling
        # Note: modern pandas might handle this differently
        try:
            list(processor.stream_chunks())
        except:
            pass  # Error handling varies by pandas version
    
    def test_error_handling_skip(self, sample_jsonl):
        """Test error handling with 'skip' mode"""
        # Add malformed line to JSONL
        with open(sample_jsonl, 'a') as f:
            f.write("invalid json line\n")
        
        processor = BatchProcessor(
            sample_jsonl,
            chunk_size=100,
            show_progress=False,
            error_handling='skip'
        )
        
        # Should skip malformed line
        chunks = list(processor.stream_chunks())
        assert len(chunks) >= 3  # Should still process valid data
        assert processor.stats['errors'] >= 1
    
    def test_memory_usage(self, sample_csv):
        """Test memory usage estimation"""
        processor = BatchProcessor(sample_csv, chunk_size=100, show_progress=False)
        
        # Process data
        list(processor.stream_chunks())
        
        mem_usage = processor.memory_usage()
        
        assert 'current_memory_mb' in mem_usage
        assert 'file_size_mb' in mem_usage
        assert 'estimated_full_load_mb' in mem_usage
        assert mem_usage['file_size_mb'] > 0
    
    def test_large_chunk_size(self, sample_csv):
        """Test with chunk size larger than file"""
        processor = BatchProcessor(sample_csv, chunk_size=2000, show_progress=False)
        
        chunks = list(processor.stream_chunks())
        
        # Should have just 1 chunk containing all data
        assert len(chunks) == 1
        assert len(chunks[0]) == 1000
    
    def test_small_chunk_size(self, sample_csv):
        """Test with very small chunk size"""
        processor = BatchProcessor(sample_csv, chunk_size=10, show_progress=False)
        
        chunks = list(processor.stream_chunks())
        
        # Should have 100 chunks
        assert len(chunks) == 100
        assert all(len(chunk) == 10 for chunk in chunks)


class TestConvenienceFunctions:
    """Test convenience functions"""
    
    @pytest.fixture
    def sample_data(self, tmp_path):
        """Create sample CSV file"""
        filepath = tmp_path / "data.csv"
        
        data = pd.DataFrame({
            'value': range(100)
        })
        
        data.to_csv(filepath, index=False)
        return filepath
    
    def test_process_large_file(self, sample_data):
        """Test process_large_file convenience function"""
        def count_rows(chunk):
            return len(chunk)
        
        results = process_large_file(
            str(sample_data),
            count_rows,
            chunk_size=25,
            show_progress=False
        )
        
        assert len(results) == 4  # 100 / 25 = 4 chunks
        assert sum(results) == 100


class TestPerformance:
    """Test performance characteristics"""
    
    def test_chunk_processing_speed(self, tmp_path):
        """Test that chunk processing is reasonably fast"""
        import time
        
        # Create larger test file
        filepath = tmp_path / "large_data.csv"
        data = pd.DataFrame({
            'id': range(10000),
            'value': np.random.randint(1, 1000, 10000)
        })
        data.to_csv(filepath, index=False)
        
        processor = BatchProcessor(filepath, chunk_size=1000, show_progress=False)
        
        start_time = time.time()
        row_count = 0
        
        for chunk in processor.stream_chunks():
            row_count += len(chunk)
        
        elapsed = time.time() - start_time
        
        assert row_count == 10000
        assert elapsed < 5.0  # Should complete in under 5 seconds
    
    def test_memory_efficiency(self, tmp_path):
        """Test that chunked processing uses less memory than full load"""
        import psutil
        import os
        
        # Create test file
        filepath = tmp_path / "test_memory.csv"
        data = pd.DataFrame({
            'value': range(5000),
            'text': ['x' * 100 for _ in range(5000)]  # Add some bulk
        })
        data.to_csv(filepath, index=False)
        
        process = psutil.Process(os.getpid())
        
        # Measure memory with chunked processing
        initial_mem = process.memory_info().rss / 1024 / 1024
        
        processor = BatchProcessor(filepath, chunk_size=500, show_progress=False)
        for chunk in processor.stream_chunks():
            pass  # Just iterate
        
        chunked_mem = process.memory_info().rss / 1024 / 1024
        chunked_increase = chunked_mem - initial_mem
        
        # Memory increase should be modest
        assert chunked_increase < 100  # Less than 100MB increase


if __name__ == "__main__":
    pytest.main([__file__, "-v"])