CXX = g++
CXXFLAGS = -O3 -mavx2 -mfma -std=c++17 -pthread -Wall 

TARGET = pi.out
SRC = pi.cpp

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $^

clean:
	rm -f $(TARGET)
