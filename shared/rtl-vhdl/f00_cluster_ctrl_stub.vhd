-- F00-class cluster controller stub, VHDL-2008 port of
-- shared/rtl/f00_cluster_ctrl_stub.v. LABELLED STUB, not a CPU.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity f00_cluster_ctrl_stub is
  generic (RING_DEPTH : natural := 16);
  port (
    clk        : in  std_logic;
    rst        : in  std_logic;
    start      : in  std_logic;
    ring_count : in  std_logic_vector(3 downto 0);
    busy       : out std_logic;
    irq_done   : out std_logic;
    ring_addr  : out std_logic_vector(3 downto 0);
    ring_data  : in  std_logic_vector(255 downto 0);
    desc_valid : out std_logic;
    desc_ready : in  std_logic;
    desc       : out std_logic_vector(255 downto 0);
    desc_done  : in  std_logic;
    desc_event : in  std_logic_vector(7 downto 0)
  );
end entity;

architecture rtl of f00_cluster_ctrl_stub is
  type state_t is (S_IDLE, S_FETCH, S_ISSUE, S_WAIT);
  signal state : state_t := S_IDLE;
  signal remaining : unsigned(3 downto 0) := (others => '0');
  signal wait_event : std_logic_vector(7 downto 0) := (others => '0');
  signal busy_r, irq_r, valid_r : std_logic := '0';
  signal addr_r : unsigned(3 downto 0) := (others => '0');
  signal desc_r : std_logic_vector(255 downto 0) := (others => '0');
begin
  busy <= busy_r;
  irq_done <= irq_r;
  ring_addr <= std_logic_vector(addr_r);
  desc_valid <= valid_r;
  desc <= desc_r;

  process(clk)
  begin
    if rising_edge(clk) then
      if rst = '1' then
        state <= S_IDLE; busy_r <= '0'; irq_r <= '0';
        addr_r <= (others => '0'); valid_r <= '0';
        desc_r <= (others => '0'); remaining <= (others => '0');
        wait_event <= (others => '0');
      else
        irq_r <= '0';
        case state is
          when S_IDLE =>
            busy_r <= '0'; valid_r <= '0';
            if start = '1' and unsigned(ring_count) /= 0 then
              busy_r <= '1';
              remaining <= unsigned(ring_count);
              addr_r <= (others => '0');
              state <= S_FETCH;
            end if;
          when S_FETCH =>
            desc_r <= ring_data;
            wait_event <= ring_data(167 downto 160);
            state <= S_ISSUE;
          when S_ISSUE =>
            valid_r <= '1';
            if valid_r = '1' and desc_ready = '1' then
              valid_r <= '0';
              state <= S_WAIT;
            end if;
          when S_WAIT =>
            if desc_done = '1' and desc_event = wait_event then
              if remaining <= 1 then
                busy_r <= '0'; irq_r <= '1'; state <= S_IDLE;
              else
                remaining <= remaining - 1;
                addr_r <= addr_r + 1;
                state <= S_FETCH;
              end if;
            end if;
        end case;
      end if;
    end if;
  end process;
end architecture;
