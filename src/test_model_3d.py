import sys
sys.path.append('.')
import torch
import model

def test_dncnn():
    print("Testing DnCNN...")
    net = model.DnCNN(D=6, in_channels=3, out_channels=1)
    x = torch.randn(2, 3, 32, 64, 64)
    y = net(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    assert y.shape == (2, 1, 32, 64, 64), f"Shape mismatch: {y.shape}"
    print("DnCNN passed.")

def test_udncnn():
    print("Testing UDnCNN...")
    net = model.UDnCNN(D=6, in_channels=3, out_channels=1)
    x = torch.randn(2, 3, 32, 64, 64)
    y = net(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    assert y.shape == (2, 1, 32, 64, 64), f"Shape mismatch: {y.shape}"
    print("UDnCNN passed.")

def test_dudncnn():
    print("Testing DUDnCNN...")
    net = model.DUDnCNN(D=6, in_channels=3, out_channels=1)
    x = torch.randn(2, 3, 32, 64, 64)
    y = net(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    assert y.shape == (2, 1, 32, 64, 64), f"Shape mismatch: {y.shape}"
    print("DUDnCNN passed.")

if __name__ == '__main__':
    try:
        test_dncnn()
        test_udncnn()
        test_dudncnn()
        print("All 3D models passed.")
    except Exception as e:
        print("Error:", e)
        import traceback
        traceback.print_exc()
