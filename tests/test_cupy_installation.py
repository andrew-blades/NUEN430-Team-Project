import cupy as cp

def test_cupy_gpu():
    print("1. Checking CuPy installation and GPU connection...")
    try:
        # Create an array on the GPU
        x_gpu = cp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        print("   Success: Created a CuPy array on the GPU.")

        print("\n2. Testing GPU computation...")
        # Perform a basic math operation to trigger CUDA kernel compilation
        y_gpu = (x_gpu ** 2) + cp.sin(x_gpu)
        
        # Force execution to finish (GPU operations are asynchronous)
        cp.cuda.Stream.null.synchronize()
        print("   Success: Computed math operations using GPU kernels.")

        print("\n3. Verifying Memory Location...")
        # Check which device the array lives on
        device = x_gpu.device
        print(f"   Success: Array is residing on GPU Device {device.id}")

        print("\n4. Transferring data back to CPU...")
        # Move data back to host memory (NumPy array)
        x_cpu = cp.asnumpy(y_gpu)
        print("   Success: Data successfully transferred back to host.")

        print("\n✅ All tests passed! CuPy is working correctly with your GPU.")

    except cp.cuda.runtime.CUDARuntimeError as e:
        print(f"\n❌ CUDA Error: CuPy is installed, but cannot communicate with the GPU.")
        print(f"   Details: {e}")
        print("   Fix: Check that your NVIDIA drivers are up to date and match your CuPy version.")
        
    except Exception as e:
        print(f"\n❌ Error: CuPy encountered an unexpected issue.")
        print(f"   Details: {e}")

if __name__ == "__main__":
    test_cupy_gpu()