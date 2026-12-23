-- GHDL self-checking testbench, mirror of shared/tb/tb_cluster.v.
-- Expected values from shared/golden.py vectors (see tb/vectors.vh).
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.env.all;

entity tb_cluster is
end entity;

architecture sim of tb_cluster is
  constant EXP_ACC_0_0 : integer := -2000;
  constant EXP_ACC_0_1 : integer := -1584;
  constant EXP_ACC_1_0 : integer := -608;
  constant EXP_ACC_1_1 : integer := -2496;
  constant EXP_ACC_2_0 : integer := 1776;
  constant EXP_ACC_2_1 : integer := -144;
  constant EXP_ACC_3_0 : integer := 1936;
  constant EXP_ACC_3_1 : integer := 2896;
  constant EXP_RED_SUM_0 : integer := 1104;
  constant EXP_RED_MAX_0 : integer := 1936;
  constant EXP_RED_SUM_1 : integer := -1328;
  constant EXP_RED_SUM_DEFECT : integer := -672;
  constant EXP_CLUSTER_RUN_CYCLES : integer := 15;

  signal clk : std_logic := '0';
  signal rst : std_logic := '1';
  signal use_stub : std_logic := '0';
  signal tb_desc_valid : std_logic := '0';
  signal tb_desc : std_logic_vector(255 downto 0) := (others => '0');
  signal stub_desc_valid : std_logic;
  signal stub_desc : std_logic_vector(255 downto 0);
  signal desc_valid : std_logic;
  signal desc : std_logic_vector(255 downto 0);
  signal desc_ready, desc_done : std_logic;
  signal desc_event : std_logic_vector(7 downto 0);
  signal mem_req_valid : std_logic;
  signal mem_req_addr : std_logic_vector(63 downto 0);
  signal mem_rsp_valid : std_logic := '0';
  signal mem_rsp_data : std_logic_vector(63 downto 0) := (others => '0');
  type host_mem_t is array (0 to 4095) of std_logic_vector(63 downto 0);
  signal host_mem : host_mem_t := (others => (others => '0'));
  signal defect_mask : std_logic_vector(3 downto 0) := "0000";
  signal tile_busy : std_logic_vector(3 downto 0);
  signal barrier_epoch : std_logic_vector(15 downto 0);
  signal barrier_done : std_logic;
  signal reduce_result : signed(31 downto 0);
  signal acc_tile_sel, acc_batch_sel : std_logic_vector(2 downto 0) := "000";
  signal acc_out : signed(31 downto 0);
  signal mesh_in_valid : std_logic := '0';
  signal mesh_in_ready : std_logic;
  signal mesh_in_data : std_logic_vector(31 downto 0) := (others => '0');
  signal mesh_out_valid : std_logic;
  signal mesh_out_ready : std_logic := '0';
  signal mesh_out_data : std_logic_vector(31 downto 0);
  signal mode_prefill, mode_ws : std_logic;
  signal kv_base : std_logic_vector(63 downto 0);
  signal active_expert : std_logic_vector(7 downto 0);
  signal stub_start : std_logic := '0';
  signal stub_busy, stub_irq : std_logic;
  signal ring_addr : std_logic_vector(3 downto 0);
  type ring_mem_t is array (0 to 15) of std_logic_vector(255 downto 0);
  signal ring_mem : ring_mem_t := (others => (others => '0'));
  signal ring_data : std_logic_vector(255 downto 0);

  function mkdesc(op, mask : integer; len : integer; dst : integer;
                  src : std_logic_vector(63 downto 0);
                  ev, expert, batch, flags : integer;
                  aux : std_logic_vector(63 downto 0))
    return std_logic_vector is
    variable d : std_logic_vector(255 downto 0);
  begin
    d := aux &
         std_logic_vector(to_unsigned(flags, 8)) &
         std_logic_vector(to_unsigned(batch, 8)) &
         std_logic_vector(to_unsigned(expert, 8)) &
         std_logic_vector(to_unsigned(ev, 8)) &
         x"0000" & x"0000" & src &
         std_logic_vector(to_unsigned(dst, 32)) &
         std_logic_vector(to_unsigned(len, 16)) &
         std_logic_vector(to_unsigned(mask, 8)) &
         std_logic_vector(to_unsigned(op, 8));
    return d;
  end function;

  function wcode(row, k : integer) return integer is
  begin
    return (row*31 + k*7 + (k/8)*3 + 5) mod 16;
  end function;

  function acode(batch, k : integer) return std_logic_vector is
  begin
    case (k + batch*3) mod 8 is
      when 0 => return x"38";
      when 1 => return x"3C";
      when 2 => return x"30";
      when 3 => return x"B8";
      when 4 => return x"00";
      when 5 => return x"44";
      when 6 => return x"34";
      when others => return x"BC";
    end case;
  end function;
begin
  clk <= not clk after 5 ns;
  desc_valid <= stub_desc_valid when use_stub = '1' else tb_desc_valid;
  desc <= stub_desc when use_stub = '1' else tb_desc;
  ring_data <= ring_mem(to_integer(unsigned(ring_addr)));

  dut : entity work.piranha_cluster
    generic map (NTILE => 4, LANES => 16, WDEPTH => 512, ADEPTH => 128)
    port map (
      clk => clk, rst => rst,
      desc_valid => desc_valid, desc_ready => desc_ready, desc => desc,
      desc_done => desc_done, desc_event => desc_event,
      mem_req_valid => mem_req_valid, mem_req_ready => '1',
      mem_req_addr => mem_req_addr,
      mem_rsp_valid => mem_rsp_valid, mem_rsp_data => mem_rsp_data,
      defect_mask_in => defect_mask, tile_busy => tile_busy,
      barrier_epoch => barrier_epoch, barrier_done => barrier_done,
      reduce_result => reduce_result,
      acc_tile_sel => acc_tile_sel, acc_batch_sel => acc_batch_sel,
      acc_out => acc_out,
      mesh_in_valid => mesh_in_valid, mesh_in_ready => mesh_in_ready,
      mesh_in_data => mesh_in_data,
      mesh_out_valid => mesh_out_valid, mesh_out_ready => mesh_out_ready,
      mesh_out_data => mesh_out_data,
      mode_prefill => mode_prefill, mode_weight_stationary => mode_ws,
      kv_base => kv_base, active_expert => active_expert
    );

  stub : entity work.f00_cluster_ctrl_stub
    port map (
      clk => clk, rst => rst, start => stub_start, ring_count => "0010",
      busy => stub_busy, irq_done => stub_irq,
      ring_addr => ring_addr, ring_data => ring_data,
      desc_valid => stub_desc_valid, desc_ready => desc_ready,
      desc => stub_desc, desc_done => desc_done, desc_event => desc_event
    );

  process(clk)
  begin
    if rising_edge(clk) then
      mem_rsp_valid <= mem_req_valid;
      if mem_req_valid = '1' then
        mem_rsp_data <= host_mem(
          to_integer(unsigned(mem_req_addr(14 downto 3))) mod 4096);
      end if;
    end if;
  end process;

  stimulus : process
    variable errors : integer := 0;
    variable cycles : integer := 0;
    variable word : std_logic_vector(63 downto 0);

    procedure check32(name : string; got : signed(31 downto 0);
                      exp : integer) is
    begin
      if to_integer(got) /= exp then
        errors := errors + 1;
        report "FAIL " & name & ": got " & integer'image(to_integer(got)) &
               " expected " & integer'image(exp) severity error;
      else
        report "ok   " & name & " = " & integer'image(exp) severity note;
      end if;
    end procedure;

    procedure send_desc(d : std_logic_vector(255 downto 0)) is
      variable timeout : integer := 0;
    begin
      wait until falling_edge(clk);
      tb_desc <= d;
      tb_desc_valid <= '1';
      while desc_ready = '0' and timeout < 1000 loop
        wait until falling_edge(clk);
        timeout := timeout + 1;
      end loop;
      wait until rising_edge(clk);
      wait until falling_edge(clk);
      tb_desc_valid <= '0';
      cycles := 0;
      while desc_done = '0' and cycles < 100000 loop
        wait until rising_edge(clk);
        wait for 1 ns;
        cycles := cycles + 1;
      end loop;
      if cycles >= 100000 then
        errors := errors + 1;
        report "FAIL descriptor timeout" severity error;
      end if;
    end procedure;
  begin
    for r in 0 to 3 loop
      for c in 0 to 3 loop
        word := (others => '0');
        for i in 0 to 15 loop
          word(i*4+3 downto i*4) :=
            std_logic_vector(to_unsigned(wcode(r, c*16+i), 4));
        end loop;
        host_mem(r*4+c) <= word;
      end loop;
    end loop;
    for b in 0 to 1 loop
      for c in 0 to 3 loop
        for h in 0 to 1 loop
          word := (others => '0');
          for i in 0 to 7 loop
            word(i*8+7 downto i*8) := acode(b, c*16+h*8+i);
          end loop;
          host_mem(512+(b*4+c)*2+h) <= word;
        end loop;
      end loop;
    end loop;

    for i in 1 to 4 loop
      wait until rising_edge(clk);
    end loop;
    wait until falling_edge(clk);
    rst <= '0';

    for r in 0 to 3 loop
      send_desc(mkdesc(1, 2**r, 4, 0,
                       std_logic_vector(to_unsigned(r*32, 64)),
                       1, 0, 1, 0, (others => '0')));
    end loop;
    send_desc(mkdesc(2, 16#0F#, 16, 0,
                     std_logic_vector(to_unsigned(4096, 64)),
                     2, 0, 2, 1, (others => '0')));
    report "DMA load done, epoch=" &
      integer'image(to_integer(unsigned(barrier_epoch))) severity note;

    send_desc(mkdesc(3, 16#0F#, 4, 0, (others => '0'),
                     3, 0, 2, 1, (others => '0')));
    report "RUN descriptor cycles (accept->done) = " &
      integer'image(cycles) severity note;
    if cycles /= EXP_CLUSTER_RUN_CYCLES then
      errors := errors + 1;
      report "FAIL RUN cycle count" severity error;
    end if;

    acc_batch_sel <= "000";
    acc_tile_sel <= "000"; wait for 1 ns;
    check32("acc tile0 batch0", acc_out, EXP_ACC_0_0);
    acc_tile_sel <= "001"; wait for 1 ns;
    check32("acc tile1 batch0", acc_out, EXP_ACC_1_0);
    acc_tile_sel <= "010"; wait for 1 ns;
    check32("acc tile2 batch0", acc_out, EXP_ACC_2_0);
    acc_tile_sel <= "011"; wait for 1 ns;
    check32("acc tile3 batch0", acc_out, EXP_ACC_3_0);
    acc_batch_sel <= "001";
    acc_tile_sel <= "000"; wait for 1 ns;
    check32("acc tile0 batch1", acc_out, EXP_ACC_0_1);
    acc_tile_sel <= "011"; wait for 1 ns;
    check32("acc tile3 batch1", acc_out, EXP_ACC_3_1);

    acc_batch_sel <= "000";
    send_desc(mkdesc(5, 16#0F#, 0, 0, (others => '0'),
                     4, 0, 1, 0, (others => '0')));
    check32("reduce sum batch0", reduce_result, EXP_RED_SUM_0);
    send_desc(mkdesc(5, 16#0F#, 0, 0, (others => '0'),
                     4, 0, 1, 16, (others => '0')));
    check32("reduce max batch0", reduce_result, EXP_RED_MAX_0);
    acc_batch_sel <= "001";
    send_desc(mkdesc(5, 16#0F#, 0, 0, (others => '0'),
                     4, 0, 1, 0, (others => '0')));
    check32("reduce sum batch1", reduce_result, EXP_RED_SUM_1);
    acc_batch_sel <= "000";

    defect_mask <= "0100";
    send_desc(mkdesc(3, 16#0F#, 4, 0, (others => '0'),
                     5, 0, 2, 1, (others => '0')));
    acc_tile_sel <= "010"; wait for 1 ns;
    check32("acc defect tile2", acc_out, 0);
    send_desc(mkdesc(5, 16#0F#, 0, 0, (others => '0'),
                     6, 0, 1, 0, (others => '0')));
    check32("reduce sum defect", reduce_result, EXP_RED_SUM_DEFECT);
    defect_mask <= "0000";

    send_desc(mkdesc(6, 16#0F#, 0, 0, (others => '0'),
                     7, 0, 1, 0, std_logic_vector(to_unsigned(3, 64))));
    send_desc(mkdesc(3, 16#0F#, 4, 0, (others => '0'),
                     8, 0, 2, 5, (others => '0')));
    acc_tile_sel <= "000"; wait for 1 ns;
    check32("acc after event-wait run", acc_out, EXP_ACC_0_0);

    send_desc(mkdesc(6, 16#03#, 0, 0, (others => '0'),
                     9, 1, 1, 0, std_logic_vector(to_unsigned(2, 64))));
    send_desc(mkdesc(3, 16#0F#, 4, 0, (others => '0'),
                     10, 1, 2, 1, (others => '0')));
    acc_tile_sel <= "001"; wait for 1 ns;
    check32("acc MoE expert tile1", acc_out, EXP_ACC_1_0);
    if active_expert /= x"01" then
      errors := errors + 1;
      report "FAIL active_expert" severity error;
    end if;

    send_desc(mkdesc(6, 16#0F#, 0, 0, x"0000000100000000",
                     11, 0, 1, 2, std_logic_vector(to_unsigned(1, 64))));
    if kv_base /= x"0000000100000000" or mode_prefill /= '1' then
      errors := errors + 1;
      report "FAIL kv_base/prefill mode" severity error;
    else
      report "ok   kv_base + prefill mode" severity note;
    end if;

    wait until falling_edge(clk);
    mesh_in_data <= x"DEADBEEF";
    mesh_in_valid <= '1';
    wait until rising_edge(clk); wait for 1 ns;
    wait until falling_edge(clk);
    mesh_in_valid <= '0';
    mesh_out_ready <= '1';
    wait until rising_edge(clk); wait for 1 ns;
    if mesh_out_data /= x"DEADBEEF" then
      errors := errors + 1;
      report "FAIL mesh data" severity error;
    else
      report "ok   mesh pass-through" severity note;
    end if;
    wait until falling_edge(clk);
    mesh_out_ready <= '0';

    ring_mem(0) <= mkdesc(4, 16#0F#, 0, 0, (others => '0'),
                          20, 0, 1, 0, (others => '0'));
    ring_mem(1) <= mkdesc(5, 16#0F#, 0, 0, (others => '0'),
                          21, 0, 1, 0, (others => '0'));
    wait until falling_edge(clk);
    use_stub <= '1';
    stub_start <= '1';
    wait until falling_edge(clk);
    stub_start <= '0';
    cycles := 0;
    while stub_irq = '0' and cycles < 10000 loop
      wait until rising_edge(clk);
      wait for 1 ns;
      cycles := cycles + 1;
    end loop;
    if cycles >= 10000 then
      errors := errors + 1;
      report "FAIL stub ring timeout" severity error;
    else
      report "ok   stub ring walk in " & integer'image(cycles) &
        " cycles, epoch=" &
        integer'image(to_integer(unsigned(barrier_epoch))) severity note;
      check32("reduce via stub", reduce_result, EXP_RED_SUM_0);
    end if;
    use_stub <= '0';

    if errors = 0 then
      report "TB PASS (0 errors)" severity note;
    else
      report "TB FAIL (" & integer'image(errors) & " errors)"
        severity error;
    end if;
    finish;
    wait;
  end process;
end architecture;
