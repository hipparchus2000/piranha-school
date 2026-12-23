-- Piranha tile, VHDL-2008 port of shared/rtl/piranha_tile.v.
-- Faithful translation for GHDL simulation/synthesis; Verilog remains
-- the reference RTL. Fixed-point FP4xFP8 emulation, see Verilog header.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity piranha_tile is
  generic (
    LANES  : natural := 16;
    WDEPTH : natural := 512;
    ADEPTH : natural := 128;
    BMAX   : natural := 8
  );
  port (
    clk           : in  std_logic;
    rst           : in  std_logic;
    disable_tile  : in  std_logic;
    cfg_valid     : in  std_logic;
    cfg_w_base    : in  std_logic_vector(15 downto 0);
    cfg_a_base    : in  std_logic_vector(15 downto 0);
    cfg_k_chunks  : in  std_logic_vector(15 downto 0);
    cfg_batch     : in  std_logic_vector(3 downto 0);
    cfg_precision : in  std_logic;
    cfg_scale_shift : in std_logic_vector(4 downto 0);
    cfg_wait_event  : in std_logic;
    event_in      : in  std_logic;
    start         : in  std_logic;
    busy          : out std_logic;
    done          : out std_logic;
    acc_sel       : in  std_logic_vector(2 downto 0);
    acc_out       : out signed(31 downto 0);
    w_wr_en       : in  std_logic;
    w_wr_addr     : in  std_logic_vector(15 downto 0);
    w_wr_data     : in  std_logic_vector(63 downto 0);
    a_wr_en       : in  std_logic;
    a_wr_addr     : in  std_logic_vector(15 downto 0);
    a_wr_half     : in  std_logic;
    a_wr_data     : in  std_logic_vector(63 downto 0)
  );
end entity;

architecture rtl of piranha_tile is
  function clog2(n : natural) return natural is
    variable v : natural := 0;
    variable x : natural := 1;
  begin
    while x < n loop
      x := x * 2;
      v := v + 1;
    end loop;
    return v;
  end function;
  constant WAW : natural := clog2(WDEPTH);
  constant AAW : natural := clog2(ADEPTH);

  type w_mem_t is array (0 to WDEPTH-1) of std_logic_vector(LANES*4-1 downto 0);
  type a_mem_t is array (0 to ADEPTH-1) of std_logic_vector(LANES*4-1 downto 0);
  signal w_mem    : w_mem_t := (others => (others => '0'));
  signal a_mem_lo : a_mem_t := (others => (others => '0'));
  signal a_mem_hi : a_mem_t := (others => (others => '0'));
  signal w_word   : std_logic_vector(LANES*4-1 downto 0) := (others => '0');
  signal a_word   : std_logic_vector(LANES*8-1 downto 0) := (others => '0');
  signal w_rd_addr : unsigned(15 downto 0) := (others => '0');
  signal a_rd_addr : unsigned(15 downto 0) := (others => '0');

  function dec_fp4(c : std_logic_vector(3 downto 0)) return signed is
    variable mag : integer;
  begin
    case c(2 downto 1) is
      when "00" => mag := to_integer(unsigned(c(0 downto 0)));
      when "01" => mag := 2 + to_integer(unsigned(c(0 downto 0)));
      when "10" => mag := 4 + 2 * to_integer(unsigned(c(0 downto 0)));
      when others => mag := 8 + 4 * to_integer(unsigned(c(0 downto 0)));
    end case;
    if c(3) = '1' then
      return to_signed(-mag, 5);
    else
      return to_signed(mag, 5);
    end if;
  end function;

  function dec_fp8(c : std_logic_vector(7 downto 0)) return signed is
    variable mag : integer;
    variable e   : integer;
    variable mant : integer;
  begin
    e := to_integer(unsigned(c(6 downto 3)));
    mant := 8 + to_integer(unsigned(c(2 downto 0)));
    if e = 15 and c(2 downto 0) = "111" then
      mag := 0;
    elsif e = 0 then
      mag := to_integer(unsigned(c(2 downto 0))) / 8;
    elsif e >= 5 then
      mag := mant * (2 ** (e - 5));
    else
      mag := mant / (2 ** (5 - e));
    end if;
    if mag > 511 then
      mag := 511;
    end if;
    if c(7) = '1' then
      return to_signed(-mag, 10);
    else
      return to_signed(mag, 10);
    end if;
  end function;

  function prod_fp4(wc : std_logic_vector(3 downto 0); a : signed(9 downto 0))
    return signed is
    variable m : signed(14 downto 0);
    variable ae : signed(14 downto 0);
  begin
    ae := resize(a, 15);
    case wc(2 downto 0) is
      when "000" => m := (others => '0');
      when "001" => m := ae;
      when "010" => m := shift_left(ae, 1);
      when "011" => m := shift_left(ae, 1) + ae;
      when "100" => m := shift_left(ae, 2);
      when "101" => m := shift_left(ae, 2) + shift_left(ae, 1);
      when "110" => m := shift_left(ae, 3);
      when others => m := shift_left(ae, 3) + shift_left(ae, 2);
    end case;
    if wc(3) = '1' then
      return -m;
    else
      return m;
    end if;
  end function;

  type state_t is (S_IDLE, S_WAIT, S_PRIME, S_RUN, S_DONE);
  signal state : state_t := S_IDLE;
  signal busy_r, done_r : std_logic := '0';
  signal w_base_r, a_base_r, k_chunks_r : unsigned(15 downto 0) := (others => '0');
  signal batch_r : unsigned(3 downto 0) := to_unsigned(1, 4);
  signal precision_r, wait_event_r : std_logic := '0';
  signal scale_shift_r : unsigned(4 downto 0) := (others => '0');
  signal chunk, total_r, idx_r : unsigned(15 downto 0) := (others => '0');
  signal bidx : unsigned(3 downto 0) := (others => '0');
  signal fetch_chunk : unsigned(15 downto 0) := (others => '0');
  signal fetch_b : unsigned(3 downto 0) := (others => '0');
  signal fetch_w_addr, fetch_a_addr : unsigned(15 downto 0) := (others => '0');
  type acc_t is array (0 to BMAX-1) of signed(31 downto 0);
  signal acc : acc_t := (others => (others => '0'));
  signal dot : signed(31 downto 0) := (others => '0');
begin
  busy <= busy_r;
  done <= done_r;
  process(acc, acc_sel, scale_shift_r)
  begin
    if is_x(acc_sel) or is_x(std_logic_vector(scale_shift_r)) then
      acc_out <= (others => '0');
    else
      acc_out <= shift_right(acc(to_integer(unsigned(acc_sel)) mod BMAX),
                             to_integer(scale_shift_r));
    end if;
  end process;

  process(clk)
  begin
    if rising_edge(clk) then
      if w_wr_en = '1' then
        w_mem(to_integer(unsigned(w_wr_addr(WAW-1 downto 0)))) <=
          w_wr_data(LANES*4-1 downto 0);
      end if;
      w_word <= w_mem(to_integer(w_rd_addr(WAW-1 downto 0)));
    end if;
  end process;

  process(clk)
  begin
    if rising_edge(clk) then
      if a_wr_en = '1' and a_wr_half = '0' then
        a_mem_lo(to_integer(unsigned(a_wr_addr(AAW-1 downto 0)))) <=
          a_wr_data(LANES*4-1 downto 0);
      end if;
      a_word(LANES*4-1 downto 0) <=
        a_mem_lo(to_integer(a_rd_addr(AAW-1 downto 0)));
    end if;
  end process;

  process(clk)
  begin
    if rising_edge(clk) then
      if a_wr_en = '1' and a_wr_half = '1' then
        a_mem_hi(to_integer(unsigned(a_wr_addr(AAW-1 downto 0)))) <=
          a_wr_data(LANES*4-1 downto 0);
      end if;
      a_word(LANES*8-1 downto LANES*4) <=
        a_mem_hi(to_integer(a_rd_addr(AAW-1 downto 0)));
    end if;
  end process;

  process(w_word, a_word, precision_r)
    variable d : signed(31 downto 0);
    variable p : signed(14 downto 0);
  begin
    d := (others => '0');
    for i in 0 to LANES-1 loop
      if precision_r = '0' then
        p := prod_fp4(w_word(i*4+3 downto i*4),
                      dec_fp8(a_word(i*8+7 downto i*8)));
        d := d + resize(p, 32);
      elsif i < LANES/2 then
        p := resize(dec_fp8(w_word(i*8+7 downto i*8)) *
                    dec_fp8(a_word(i*8+7 downto i*8)), 15);
        d := d + resize(p, 32);
      end if;
    end loop;
    dot <= d;
  end process;

  process(clk)
    variable next_chunk, fetch_next_chunk : unsigned(15 downto 0);
    variable next_b, fetch_next_b : unsigned(3 downto 0);
    procedure prime_fetch is
    begin
      w_rd_addr <= w_base_r;
      a_rd_addr <= a_base_r;
      if batch_r > 1 then
        fetch_chunk <= to_unsigned(0, 16);
        fetch_b <= to_unsigned(1, 4);
        fetch_w_addr <= w_base_r;
        fetch_a_addr <= a_base_r + k_chunks_r;
      else
        fetch_chunk <= to_unsigned(1, 16);
        fetch_b <= to_unsigned(0, 4);
        fetch_w_addr <= w_base_r + 1;
        fetch_a_addr <= a_base_r + 1;
      end if;
    end procedure;
    procedure advance_fetch is
    begin
      if fetch_b + 1 < batch_r then
        fetch_next_b := fetch_b + 1;
        fetch_next_chunk := fetch_chunk;
      else
        fetch_next_b := to_unsigned(0, 4);
        fetch_next_chunk := fetch_chunk + 1;
      end if;
      fetch_chunk <= fetch_next_chunk;
      fetch_b <= fetch_next_b;
      if fetch_next_b /= 0 then
        fetch_a_addr <= fetch_a_addr + k_chunks_r;
      else
        fetch_w_addr <= fetch_w_addr + 1;
        fetch_a_addr <= a_base_r + fetch_next_chunk;
      end if;
    end procedure;
  begin
    if rising_edge(clk) then
      if rst = '1' then
        state <= S_IDLE; busy_r <= '0'; done_r <= '0';
        chunk <= (others => '0'); bidx <= (others => '0');
        idx_r <= (others => '0'); total_r <= (others => '0');
        fetch_chunk <= (others => '0'); fetch_b <= (others => '0');
        fetch_w_addr <= (others => '0'); fetch_a_addr <= (others => '0');
        w_base_r <= (others => '0'); a_base_r <= (others => '0');
        k_chunks_r <= (others => '0');
        batch_r <= to_unsigned(1, 4);
        precision_r <= '0'; wait_event_r <= '0';
        scale_shift_r <= (others => '0');
        w_rd_addr <= (others => '0'); a_rd_addr <= (others => '0');
        acc <= (others => (others => '0'));
      else
        done_r <= '0';
        if cfg_valid = '1' and state = S_IDLE then
          w_base_r <= unsigned(cfg_w_base);
          a_base_r <= unsigned(cfg_a_base);
          k_chunks_r <= unsigned(cfg_k_chunks);
          if unsigned(cfg_batch) = 0 then
            batch_r <= to_unsigned(1, 4);
          elsif unsigned(cfg_batch) > BMAX then
            batch_r <= to_unsigned(BMAX, 4);
          else
            batch_r <= unsigned(cfg_batch);
          end if;
          precision_r <= cfg_precision;
          wait_event_r <= cfg_wait_event;
          scale_shift_r <= unsigned(cfg_scale_shift);
        end if;
        case state is
          when S_IDLE =>
            busy_r <= '0';
            if start = '1' then
              acc <= (others => (others => '0'));
              chunk <= (others => '0'); bidx <= (others => '0');
              idx_r <= (others => '0');
              if disable_tile = '1' or k_chunks_r = 0 then
                state <= S_DONE; busy_r <= '1';
              elsif wait_event_r = '1' and event_in = '0' then
                state <= S_WAIT; busy_r <= '1';
              else
                prime_fetch;
                state <= S_PRIME; busy_r <= '1';
              end if;
            end if;
          when S_WAIT =>
            if event_in = '1' then
              prime_fetch;
              state <= S_PRIME;
            end if;
          when S_PRIME =>
            w_rd_addr <= fetch_w_addr;
            a_rd_addr <= fetch_a_addr;
            advance_fetch;
            state <= S_RUN;
          when S_RUN =>
            acc(to_integer(bidx)) <= acc(to_integer(bidx)) + dot;
            if chunk + 1 >= k_chunks_r and bidx + 1 >= batch_r then
              state <= S_DONE;
            else
              idx_r <= idx_r + 1;
              if bidx + 1 < batch_r then
                next_b := bidx + 1; next_chunk := chunk;
              else
                next_b := to_unsigned(0, 4); next_chunk := chunk + 1;
              end if;
              chunk <= next_chunk; bidx <= next_b;
              w_rd_addr <= fetch_w_addr;
              a_rd_addr <= fetch_a_addr;
              advance_fetch;
            end if;
          when S_DONE =>
            done_r <= '1'; busy_r <= '0'; state <= S_IDLE;
        end case;
      end if;
    end if;
  end process;
end architecture;
